"""Stage 3: live deployment through unitree_sdk2py.

High-level control with LocoClient, then upper-body targets published on
``rt/arm_sdk`` at 50 Hz with the blend weight in ``motor_cmd[29].q``. Handover
protocol: release any stale takeover first, read a fresh LowState, and always
release the arms in teardown (normal end, Ctrl-C, or exception).

Two modes, ``--mode`` (required, no default). FSM 200 is Unitree's *main
operation* mode; entering it is what gives this process the arms (arm_sdk) and
the base (LocoClient.Move) — "control mode" in the messages below.

  gantry    we never command the legs or the base (Unitree's controller holds the legs in
            FSM 200; no walking, no sit). Hanging in a gantry. Found limp (not a standing
            FSM): Damp -> FSM 4 (locked stand) -> FSM 200 (control mode) -> run -> release
            arms. Found standing: as standing below.
  standing  we command the legs through LocoClient (walks, sit). The robot already standing
            under its own controller (4, 200, 500, 501, 801, 802): run -> release arms, in
            that FSM. Never damps.

A run changes no FSM: it runs and ends in the FSM it found (only a sit is stood up from,
to 200). 

The arms are taken where they are (a 2 s weight ramp, nothing moves) and
released where the last tool left them; no move to a neutral pose, no
countdown.

Walking (``--mode standing`` only; gantry never walks): a tool's ``Action.base`` velocity is sent as
``LocoClient.Move(vx, vy, vyaw)`` from a 10 Hz commander thread (the RPC blocks,
so it never runs on the tick thread), clamped to ``config.BASE_VEL_MAX``. Move
is a 1 s dead-man command on the robot; the commander re-sends while a command
is set, sends ``StopMove`` when it clears, and stops before the arms are
released. Move works in FSM 200, so no extra FSM transition is needed.
Pre-flight for walking: standing on the floor or hoisted with feet touching,
~2 m clear in every direction, no tether to snag, spotter on the remote (L2+B).

Camera: for the agent (which decides on it), the head camera is streamed over WebRTC
(``$UNITREE_ROBOT_IP``, ``$UNITREE_AES_128_KEY``) and connected *before* any FSM
transition, so a bad camera link fails before the robot is touched. The robot
accepts one WebRTC client: disconnect the Unitree app first.

Pre-flight:
  * robot NOT in debug mode
  * clear space around the arms
  * someone on the remote with L2+B ready

    g1 run tpose --mode standing           # the robot ($UNITREE_IFACE)
    g1 run tpose --sim                     # the twin, the same code over DDS on lo0

Every SDK object comes from ``self.link`` (``envs/link.py``), and every sleep and
clock read goes through it too, so the tests run this class unchanged on the
in-process twin's clock (``envs/sim.py``). ``args.sim`` makes the monitor strict and
reads the twin's verdict at the end.
"""
from __future__ import annotations

import argparse
import math
import os
import threading
import time
from typing import Optional

import numpy as np

from g1.camera import WebRTCCamera
from g1.core import limits
from g1.core.action import Action
from g1.core.config import (ARM_SDK_WEIGHT_IDX, AUDIO_METHODS, BASE_VEL_MAX, CONTROL_DT, FSM_SIT_TO_STAND, LOCO_FSM, LOCO_METHODS, NUM_JOINTS,
                            UPPER_BODY, WAIST)
from g1.envs import sdk
from g1.envs.base import Env, EnvAbort, shield_sigint
from g1.envs.link import DdsLink, dds_domain, is_loopback
from g1.envs.monitor import JointMonitor, TooManyViolations


FSM_LOCKED_STAND = 4
FSM_MAIN = 200
MODES = ("gantry", "standing")


class Health:
    """LowState arrival times. In a run, ``ArmSdk.poll`` ticks it when a new sample was taken
    (so the rate is at most one a control tick); g1 status ticks it in its callback, per sample."""

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.count = 0
        self.last = 0.0            # clock() of the newest LowState
        self._window: list[float] = []

    def tick(self) -> None:
        now = self.clock()
        self.count += 1
        self.last = now
        self._window.append(now)
        if len(self._window) > 1500:
            del self._window[:500]

    def rate(self, seconds: float = 1.0) -> float:
        now = self.clock()
        return sum(1 for t in self._window if t > now - seconds) / seconds

    def age_ms(self) -> float:
        return math.inf if not self.count else (self.clock() - self.last) * 1e3


class ArmSdk:
    """Thin publisher for rt/arm_sdk plus a LowState reader. ``poll()`` takes the newest
    LowState into ``state``, once a tick: never a callback per sample (``DdsLink.lowstate_reader``)."""

    def __init__(self, health: Optional[Health] = None, link=None, waist_locked: bool = False,
                 waist_tilt_locked: bool = False) -> None:
        self.link = link or DdsLink()
        self.waist_locked = waist_locked      # every message holds the whole waist straight at waist_lock_kp/kd
        self.waist_tilt_locked = waist_tilt_locked   # roll and pitch held at 0; yaw follows the tools, stiff too
        self.state = None
        self.health = health or Health()
        self.crc = self.link.crc()
        self.sub = self.link.lowstate_reader()
        self.pub = self.link.arm_sdk()
        self.cmd = self.link.lowcmd()
        # Zero gains everywhere so a stale buffer can never command the legs.
        for j in range(NUM_JOINTS):
            mc = self.cmd.motor_cmd[j]
            mc.q = mc.dq = mc.tau = mc.kp = mc.kd = 0.0

    def poll(self):
        """Take the newest LowState, if one came since the last poll; returns ``state``."""
        msg = self.sub.take() if self.sub is not None else None
        if msg is not None:
            self.state = msg
            self.health.tick()
        return self.state

    def fresh_state(self, settle: float = limits.get("lowstate_settle_s"),
                    timeout: float = limits.get("lowstate_timeout_s"), iface: str = "") -> np.ndarray:
        t0 = self.link.now()
        while self.poll() is None:
            if self.link.now() - t0 > timeout:
                raise TimeoutError(f"no LowState received in {timeout:.0f}s on {iface or 'the interface'}: "
                                   "the DDS link (interface, subnet, the robot's services); run g1 status")
            self.link.sleep(limits.get("lowstate_poll_s"))
        self.link.sleep(settle)
        return np.array([m.q for m in self.poll().motor_state[:NUM_JOINTS]])

    def release(self, duration: float = limits.get("release_s")) -> None:
        """Publish weight=0 with zero gains so ai_sport drops any arm_sdk takeover."""
        for j in UPPER_BODY:
            mc = self.cmd.motor_cmd[j]
            mc.q = mc.dq = mc.tau = mc.kp = mc.kd = 0.0
        self.cmd.motor_cmd[ARM_SDK_WEIGHT_IDX].q = 0.0
        self.cmd.crc = self.crc.Crc(self.cmd)
        for _ in range(int(duration / CONTROL_DT)):
            self.pub.Write(self.cmd)
            self.link.sleep(CONTROL_DT)

    def close(self) -> None:
        """Delete the LowState reader: in g1 start the process outlives the run."""
        close = getattr(self.sub, "Close", None)
        if close is not None:
            close()
        self.sub = None

    def send(self, action: Action) -> None:
        for j in action.joints:
            mc = self.cmd.motor_cmd[j]
            mc.q = float(action.q[j])
            mc.dq = 0.0
            mc.tau = 0.0
            mc.kp = action.kp
            mc.kd = action.kd
        if self.waist_locked or self.waist_tilt_locked:
            # whatever a tool sent: the waist stiff (waist_lock_kp/kd), roll and pitch at 0 (tilting the torso tipped
            # the robot); yaw too when turns_waist is false, else where the tool turned it (look, point_to)
            held = WAIST if self.waist_locked else WAIST[1:]
            for j in WAIST:
                mc = self.cmd.motor_cmd[j]
                if j in held:
                    mc.q = 0.0
                mc.dq = mc.tau = 0.0
                mc.kp, mc.kd = limits.get("waist_lock_kp"), limits.get("waist_lock_kd")
        self.cmd.motor_cmd[ARM_SDK_WEIGHT_IDX].q = float(action.weight)
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)


class BaseCommander:
    """Owns LocoClient.Move on its own thread with a latest-only command slot.
    ``command(base)`` never blocks; the worker re-sends every ``period`` seconds
    while a command is set and sends StopMove once when it clears or on stop.
    Without the thread (the lockstep twin) the link calls ``poll(now)`` every tick
    and it sends exactly what the worker would."""

    def __init__(self, loco, period: float = limits.get("base_send_period_s"), vel_max=BASE_VEL_MAX) -> None:
        self.loco = loco
        self.period = period
        self.limits = np.asarray(vel_max, dtype=float)
        self._cond = threading.Condition()
        self._cmd = None
        self._changed = False
        self._stop = False
        self._thread: threading.Thread | None = None
        self._last_sent = None
        self._sent_at = -math.inf
        self.calls = 0
        self.failures = 0
        self.latency_max = 0.0
        self._latency_sum = 0.0
        self.last = None                  # (name, code, latency_s) of the newest RPC

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="base-commander", daemon=True)
        self._thread.start()

    def command(self, base) -> None:
        if base is not None:
            base = tuple(float(v) for v in np.clip(base, -self.limits, self.limits))
        with self._cond:
            self._cmd = base
            self._changed = True
            self._cond.notify()

    def stop(self, join: float = 3.0) -> None:
        with self._cond:
            self._cmd = None
            self._stop = True
            self._changed = True
            self._cond.notify()
        t = self._thread
        if t is not None:
            t.join(timeout=join)     # the robot's own 1 s dead-man is the backstop
        elif self._last_sent is not None:
            self._send(self.loco.StopMove, "StopMove")
            self._last_sent = None

    def poll(self, now: float) -> None:
        """One pass of the worker's loop at time ``now``: Move on a change or every
        ``period`` while a command is set; StopMove once when it has cleared."""
        with self._cond:
            cmd, changed = self._cmd, self._changed
            self._changed = False
        if cmd is not None:
            if changed or now - self._sent_at >= self.period - 1e-9:
                self._send(lambda: self.loco.Move(*cmd), "Move")
                self._last_sent, self._sent_at = cmd, now
        elif self._last_sent is not None:
            self._send(self.loco.StopMove, "StopMove")
            self._last_sent = None

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._changed or self._stop, timeout=self.period)
                cmd, stop = self._cmd, self._stop
                self._changed = False
            if stop:
                break
            if cmd is not None:
                self._send(lambda: self.loco.Move(*cmd), "Move")
                self._last_sent = cmd
            elif self._last_sent is not None:
                self._send(self.loco.StopMove, "StopMove")
                self._last_sent = None
        if self._last_sent is not None:
            self._send(self.loco.StopMove, "StopMove")
            self._last_sent = None

    def _send(self, fn, name: str = "Move") -> None:
        t0 = time.monotonic()
        try:
            code = fn()
        except Exception as e:           # a failed RPC must not kill the commander
            code = e
        dt = time.monotonic() - t0
        self.calls += 1
        self._latency_sum += dt
        self.latency_max = max(self.latency_max, dt)
        self.last = (name, code, dt)
        if code not in (0, None):
            self.failures += 1
            if self.failures <= 3:
                print(f"base: command failed ({sdk.explain(code)})")

    def summary(self) -> str:
        if not self.calls:
            return "base: no commands sent"
        return (f"base: {self.calls} command(s), {self.failures} failure(s), RPC latency mean "
                f"{self._latency_sum / self.calls * 1e3:.0f} ms max {self.latency_max * 1e3:.0f} ms")


class RobotEnv(Env):
    name = "robot"
    monitor = None        # created in setup(); report-only
    link_cls = DdsLink

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.link = self.link_cls()

    def _check_args(self) -> None:
        if not self.args.iface:
            raise SystemExit("the robot's network interface is not set: put UNITREE_IFACE=<iface or IP> in .env")
        if self.args.mode not in MODES:
            raise SystemExit("the robot needs --mode gantry|standing (no default: "
                             "gantry damps the robot at the end, standing does not)")

    def _open_camera(self):
        """The head camera, connected before any FSM change: the shared-memory frames of a
        ``g1 twin`` on this machine; on the robot's own Jetson, the video hub's multicast
        decoded in hardware (DirectCamera); from any other machine, the robot's WebRTC stream."""
        source = getattr(self.args, "camera_source", "auto")
        if source == "shm" or (source == "auto" and is_loopback(self.args.iface)):
            from g1.camera import ShmCamera
            domain = dds_domain(self.args.iface, getattr(self.args, "domain", None))
            camera = ShmCamera(domain, timeout=self.args.camera_timeout)
            print(f"camera: g1 twin's head camera (shared memory, domain {domain})")
            camera.start()
            return camera
        from g1.camera import DirectCamera, on_the_jetson
        if source == "direct" or (source == "auto" and on_the_jetson()):
            camera = DirectCamera(self.args.iface, timeout=self.args.camera_timeout)
            print(f"camera: direct on the Jetson (the video hub's multicast on {self.args.iface}, hardware decode)")
            t0 = time.monotonic()
            camera.start()
            print(f"camera: first frame {camera.latest().image.shape} after {time.monotonic() - t0:.1f}s")
            return camera
        if not self.args.camera_ip:
            raise SystemExit("this run uses the camera: pass --camera-ip or set "
                             "$UNITREE_ROBOT_IP")
        key = os.environ.get("UNITREE_AES_128_KEY")
        if not key:
            print("warning: $UNITREE_AES_128_KEY not set; firmware >= 1.5.1 needs it "
                  "(see unitree-fetch-aes-key)")
        print(f"camera: connecting to {self.args.camera_ip}")
        t0 = time.monotonic()
        camera = WebRTCCamera(self.args.camera_ip, key, timeout=self.args.camera_timeout)
        camera.start()
        print(f"camera: first frame {camera.latest().image.shape} after {time.monotonic() - t0:.1f}s")
        return camera

    def _make_monitor(self) -> JointMonitor:
        if getattr(self.args, "sim", False):
            # the twin: the pre-flight, strict; the legs are the onboard controller's, held to the hardware limits
            return JointMonitor(margin=self.args.margin, max_vel=self.args.max_vel,
                                max_violations=self.args.max_violations, leg_margin=0.0)
        # the robot: report-only: flag any joint that left its bounds, but never stop a live run
        return JointMonitor(strict=False, gate_targets=False, gate_velocity=False, gate_base=False)

    def _walk_banner(self) -> None:
        if getattr(self.args, "sim", False):
            return
        print("WALKING ENABLED (--mode standing): the program may drive the base (Move, <= "
              f"{BASE_VEL_MAX[0]} m/s). On the floor, ~2 m clear all round, spotter on the remote with L2+B.")

    def setup(self) -> None:
        self._check_args()
        link = self.link
        self.trace = None
        if getattr(self.args, "trace", None):
            from g1.envs.trace import Trace
            self.trace = Trace(self.args.trace, "sim" if self.args.sim else self.name)
        self.camera = None
        shared_camera = getattr(self.args, "camera_shared", None)
        self._camera_shared = False
        if self.use_camera and shared_camera is not None:
            self.camera, self._camera_shared = shared_camera, True   # g1 start's: it stays open after the run
            print("camera: the session's (shared with this run)")
        elif self.use_camera:
            self.camera = self._open_camera()          # before any FSM change

        domain = dds_domain(self.args.iface, getattr(self.args, "domain", None))
        self._say(f"dds: ChannelFactoryInitialize({domain}, {self.args.iface!r})")
        link.init(domain, self.args.iface)
        self.link_health = Health(clock=link.now)     # the live link monitor (self.health is report()'s summary)
        shared_loco = getattr(self.args, "loco_shared", None)
        if shared_loco is not None:            # g1 start's clients: no second client in its process
            self.loco = shared_loco
        else:
            self.loco = link.loco()
            self.loco.SetTimeout(limits.get("rpc_timeout_s"))
            self.loco.Init()
        self.seated = False                    # a sit tool sat it down: the teardown stands it up
        self.audio = None
        self.audio_calls = 0
        self._audio_warned = False
        shared_audio = getattr(self.args, "audio_shared", None)
        if shared_audio is not None:
            self.audio = shared_audio
        else:
            try:
                self.audio = link.audio()
                self.audio.SetTimeout(limits.get("rpc_timeout_s"))
                self.audio.Init()
                code, volume = self._call(self.audio, "GetVolume")
                if code == 0:
                    print(f"audio: volume {volume}")
                else:
                    raise RuntimeError(sdk.explain(code))
            except Exception as e:              # a robot without the voice service still runs
                print(f"warning: audio service unavailable ({e}); say will be skipped")
                self.audio = None
        self.microphone = None
        shared = getattr(self.args, "microphone", None)
        self._microphone_shared = False
        if getattr(self.args, "hears", False) and shared is not None:
            self.microphone, self._microphone_shared = shared, True     # talk's: it stays open after the run
            print("microphone: talk's (the robot's speech recognition), shared with this run")
        elif getattr(self.args, "hears", False):  # the task listens: the robot's speech recognition
            from g1.microphone import TOPIC, subscribe
            self.microphone = subscribe(link, self.clock)
            if self.microphone is not None:
                print(f"microphone: listening on {TOPIC} (the robot's speech recognition"
                      + ("" if getattr(self.args, "sim", False) else "; voice interaction must be on in the Unitree app")
                      + ")")

        # A run stays in the FSM it finds (g1 start brings the robot up; /fsm switches it): no FSM change,
        # before or after. Only a gantry robot found limp gets the full bring-up first (Damp -> 4 -> 200).
        self.initial_fsm = self._fsm()
        self._say(f"fsm at start: {sdk.fsm_name(self.initial_fsm)}")
        if self.initial_fsm not in sdk.RUN_FSMS:
            if self.args.mode != "gantry":
                raise SystemExit(f"--mode standing needs a robot standing under its own controller, but it "
                                 f"reports FSM {sdk.fsm_name(self.initial_fsm)}; stand it up first (or use --mode gantry)")
            self._require(self._call(self.loco, "Damp")[0], "Damp")
            link.sleep(limits.get("gantry_damp_s"))
            self._require(self._call(self.loco, "SetFsmId", FSM_LOCKED_STAND)[0], "SetFsmId(4)")
            print(f"fsm: {sdk.fsm_name(FSM_LOCKED_STAND)}")
            link.sleep(limits.get("gantry_lock_stand_s"))
            self._enter_main(link)
        else:
            print(f"control mode in FSM {sdk.fsm_name(self.initial_fsm)}: no FSM change")
        self.arm = ArmSdk(self.link_health, link=link, waist_locked=bool(getattr(self.args, "waist_locked", False)),
                          waist_tilt_locked=bool(getattr(self.args, "waist_tilt_locked", False)))
        gains = f"kp {limits.get('waist_lock_kp'):g}, kd {limits.get('waist_lock_kd'):g}"
        if getattr(self.arm, "waist_locked", False):
            print(f"waist: locked straight ({gains}) for this run")
        elif getattr(self.arm, "waist_tilt_locked", False):
            print(f"waist: roll and pitch held at 0, yaw free ({gains}) for this run")
        try:
            self.monitor = self._make_monitor()
            self.base = None
            if self.can_walk:
                self._walk_banner()
                self.base = BaseCommander(self.loco)
                link.start_commander(self.base)
        except BaseException:                   # setup failed: no teardown follows, so close the reader here
            self.arm.close()
            raise

    # -- the SDK, checked ---------------------------------------------------------------------
    def _call(self, client, name: str, *args, label: Optional[str] = None, **kw):
        if label is None:
            label = ("LocoClient" if client is getattr(self, "loco", None) else
                     "AudioClient" if client is getattr(self, "audio", None) else type(client).__name__)
        return sdk.call(client, name, *args, log=self.sdk_log, verbose=self.verbose, label=label, **kw)

    def _require(self, code: int, what: str) -> None:
        """A failed call during bring-up stops before the arms are touched."""
        if code == 0:
            return
        hint = ("no reply from the robot: check the interface and the DDS link (g1 status)"
                if sdk.is_transport(code) else
                "the robot refused: the app or the remote may own the FSM, or it is in a protection state "
                "(g1 status shows what it reports)")
        raise SystemExit(f"{what} failed with {sdk.explain(code)}; {hint}")

    def _enter_main(self, link) -> None:
        """SetFsmId(200) and wait for it (the gantry bring-up from limp); stops before the arms if not."""
        print(f"entering control mode (FSM {FSM_MAIN}, main operation)")
        self._require(self._call(self.loco, "SetFsmId", FSM_MAIN)[0], f"SetFsmId({FSM_MAIN})")
        t0 = link.now()
        while True:
            fsm = self._fsm()
            self._say(f"fsm: {sdk.fsm_name(fsm)} after {link.now() - t0:.1f}s")
            if fsm == FSM_MAIN:
                return
            if link.now() - t0 > limits.get("fsm_enter_timeout_s"):
                raise SystemExit(f"the robot did not enter FSM {FSM_MAIN} within {limits.get('fsm_enter_timeout_s'):g} s (reports "
                                 f"{sdk.fsm_name(fsm)}): another controller may own the FSM, or it is in "
                                 "a protection state; check the app and the remote, run g1 status")
            link.sleep(limits.get("fsm_poll_s"))

    def _fsm(self):
        code, fsm = self._call(self.loco, "GetFsmId")
        if code != 0:
            self._require(code, "GetFsmId")
        return fsm

    def _say(self, text: str) -> None:
        if self.verbose:
            print(text)

    def teardown(self) -> None:
        # Whatever happened (normal end, Ctrl-C, exception): release the arms,
        # then Damp (gantry) or return to the FSM the robot was in (standing).
        # The camera is closed last; it never gates the arm release.
        with shield_sigint("interrupt ignored: finishing the hand-over to the onboard controller"):
            try:
                self._teardown_robot()
            finally:
                camera = getattr(self, "camera", None)
                if camera is not None:
                    if not getattr(self, "_camera_shared", False):
                        camera.stop()
                mic = getattr(self, "microphone", None)
                close = getattr(getattr(mic, "subscription", None), "Close", None)
                if close is not None and not getattr(self, "_microphone_shared", False):
                    close()
                trace = getattr(self, "trace", None)
                if trace is not None:
                    trace.save()

    def _teardown_robot(self) -> None:
        """Nothing here raises: the release must always finish."""
        base = getattr(self, "base", None)
        if base is not None:
            print("Stopping the base")
            base.stop()                  # StopMove before the arms are released
        arm = getattr(self, "arm", None)
        if arm is not None:
            print("leaving control mode: releasing the arms")
            try:
                arm.release()
            finally:
                close = getattr(arm, "close", None)
                if close is not None:
                    close()                      # the LowState subscriber ends with the run, whatever happened
        loco = getattr(self, "loco", None)
        if loco is None:
            return
        if getattr(self, "seated", False):
            self._stand_up(loco)
        if getattr(self, "seated", False):           # the run stays in 200; a sit it could not stand up from:
            print(f"warning: the robot is still seated; stand it up with the remote "
                  f"(SetFsmId({FSM_SIT_TO_STAND}), then FSM {FSM_MAIN})")
        code, fsm = self._call(loco, "GetFsmId")
        print(f"fsm: {sdk.fsm_name(fsm) if code == 0 else sdk.explain(code)}; done")

    def _stand_up(self, loco) -> None:
        """After a sit: SetFsmId(801), wait for a standing FSM, then back to main operation.
        Never raises; a robot that does not stand stays seated and ``seated`` stays set."""
        print("standing up from the sit")
        code, _ = self._call(loco, "SetFsmId", FSM_SIT_TO_STAND)
        if code != 0:
            print(f"warning: sit to stand (SetFsmId({FSM_SIT_TO_STAND})) failed: {sdk.explain(code)}")
            return
        end = self.link.now() + limits.get("sit_stand_timeout_s")
        fsm = None
        while self.link.now() < end:
            self.link.sleep(limits.get("fsm_poll_s"))
            code, fsm = self._call(loco, "GetFsmId")
            if code == 0 and fsm in sdk.STANDING_FSMS:
                break
        else:
            print(f"warning: no standing FSM within {limits.get('sit_stand_timeout_s')} s "
                  f"(last {sdk.fsm_name(fsm)})")
            return
        if fsm != FSM_MAIN:
            code, _ = self._call(loco, "SetFsmId", FSM_MAIN)
            self.link.sleep(limits.get("restore_fsm_s"))
        self.seated = False
        print(f"stood up (FSM {sdk.fsm_name(fsm)})")

    def reset(self) -> np.ndarray:
        self.arm.release()                    # drop any stale arm_sdk takeover
        q0 = self.arm.fresh_state(iface=self.args.iface)
        self._say(f"lowstate: first message, age {self.link_health.age_ms():.0f} ms, {self.link_health.rate():.0f}/s")
        self.overruns = 0
        self.ticks = 0
        self._wall = self.link.now()
        self._tick_at = None              # when the last tick ended, for the longest gap between two
        self.max_tick_gap = 0.0
        self._health_at = self.link.now()
        if self.args.sim:
            self._twin_begin()
        return q0

    def frame(self):
        return None if self.camera is None else self.camera.latest()

    def source(self):
        return self.camera

    @property
    def can_walk(self) -> bool:
        """Standing on its own feet it may walk; hanging in a gantry it never does."""
        return self.args.mode == "standing"

    @property
    def has_loco(self) -> bool:
        return True                    # LocoClient is always up on the robot

    def _motor(self, attr: str):
        arm = getattr(self, "arm", None)
        if arm is None or arm.state is None:
            return None
        return np.array([getattr(m, attr) for m in arm.state.motor_state[:NUM_JOINTS]], dtype=float)

    def joint_vel(self):
        return self._motor("dq")

    def joint_torque(self):
        return self._motor("tau_est")

    def imu_quat(self):
        imu = getattr(getattr(getattr(self, "arm", None), "state", None), "imu_state", None)
        return None if imu is None else np.asarray(imu.quaternion, dtype=float)

    def step(self, action: Action) -> np.ndarray:
        bad = [j for j in action.joints if j not in UPPER_BODY]
        if bad:
            raise RuntimeError(f"arm_sdk can only command waist+arms, the program tried {bad}")
        base = getattr(self, "base", None)
        if action.base is not None and base is None:
            raise RuntimeError("the program commands the base, and --mode gantry never walks")
        if base is not None:
            base.command(action.base)
        if action.command is not None:
            self._command(*action.command)
        self.arm.send(action)
        self._wall += CONTROL_DT
        lag = self._wall - self.link.now()
        if lag > 0:
            self.link.sleep(lag)
        elif lag < -CONTROL_DT:
            self.overruns += 1          # the program step took longer than a tick
        now, last = self.link.now(), getattr(self, "_tick_at", None)
        if last is not None:
            self.max_tick_gap = max(getattr(self, "max_tick_gap", 0.0), now - last)
        self._tick_at = now
        q = np.array([m.q for m in self.arm.poll().motor_state[:NUM_JOINTS]])
        if self.monitor is not None:
            self._observe(q, action)
        if getattr(self, "trace", None) is not None:
            imu = getattr(self.arm.state, "imu_state", None)
            self.trace.add(self.clock(), action, q, self.joint_vel(), self.joint_torque(),
                           None if imu is None else list(imu.quaternion), self._true_base())
        self.ticks += 1
        if self.verbose and self.link.now() - self._health_at >= limits.get("health_period_s") - 1e-6:
            self._health_at = self.link.now()
            print(self.health_line())
        return q

    def _observe(self, q: np.ndarray, action: Action) -> None:
        if not getattr(self.args, "sim", False):
            self.monitor.observe(q)
            return
        try:
            self.monitor.observe(q, action)
        except TooManyViolations as e:
            raise EnvAbort(str(e)) from None

    def _true_base(self):
        return None                      # the robot has no ground truth; the twin does

    def health_line(self) -> str:
        """One line a second with G1_VERBOSE=1: the link, the tick, the base, the camera."""
        h = getattr(self, "link_health", None)
        parts = [f"t={self.ticks * CONTROL_DT:6.1f}"]
        if h is not None:
            parts.append(f"lowstate new on {h.rate():.0f} polls/s (age {h.age_ms():.0f} ms)")
        parts.append(f"ticks {self.ticks} overruns {getattr(self, 'overruns', 0)}")
        base = getattr(self, "base", None)
        if base is not None and base.last is not None:
            name, code, dt = base.last
            parts.append(f"base {name} {'ok' if code in (0, None) else sdk.explain(code)} {dt * 1e3:.0f} ms")
        cam = getattr(self, "camera", None)
        if cam is not None:
            f = cam.latest()
            parts.append(f"camera {cam.count} frames" + (f", age {(self.clock() - f.stamp) * 1e3:.0f} ms" if f else ""))
        return "  ".join(parts)

    def _command(self, name: str, kw: dict) -> None:
        """One onboard call, routed by its allow-list: LocoClient for gestures,
        AudioClient for speech. A failed speech never stops a live run."""
        if name in LOCO_METHODS:
            client, label = self.loco, "LocoClient"
        elif name in AUDIO_METHODS:
            client, label = getattr(self, "audio", None), "AudioClient"
            if client is None:
                if not self._audio_warned:
                    print("warning: audio unavailable; say skipped")
                    self._audio_warned = True
                return
            if not getattr(self.args, "speaker", True):   # g1 start's /speaker off: printed, never said
                print(f"robot (speaker off): {kw.get('text', '')}")
                self.last_command = {"name": name, "args": dict(kw), "code": 0, "speaker": "off"}
                return
            self.audio_calls += 1
        else:
            raise RuntimeError(f"onboard call {name!r} is not allowed (allowed: {sorted(LOCO_METHODS | AUDIO_METHODS)})")
        if name in LOCO_FSM:                 # an FSM switch: SetFsmId itself, for its return code
            fsm = LOCO_FSM[name]
            print(f"{label}.{name}: SetFsmId({fsm})")
            code, data = self._call(client, "SetFsmId", fsm, label=label)
            self.last_command = {"name": name, "args": {"fsm_id": fsm}, "code": code}
            if code != 0:
                raise RuntimeError(f"{label}.SetFsmId({fsm}) ({name}) failed: "
                                   f"{sdk.explain(code) if code != -1 else data}")
            self.seated = True
            return
        print(f"{label}.{name}({kw})")
        code, data = self._call(client, name, label=label, **kw)
        if code == -1 and label != "AudioClient":
            raise RuntimeError(f"{label}.{name} raised: {data}")
        self.last_command = {"name": name, "args": dict(kw), "code": code}
        if code != 0:
            print(f"warning: {label}.{name} returned {sdk.explain(code) if code != -1 else data}")

    @property
    def has_audio(self) -> bool:
        return getattr(self, "audio", None) is not None

    def report(self) -> bool:
        sim = getattr(self.args, "sim", False)
        monitor = getattr(self, "monitor", None)
        ok = True
        health: dict = {"joint_check": None, "violations": None, "violation_kinds": [], "overruns": 0,
                        "overrun_fraction": None, "max_tick_gap_s": None, "timing": None, "load_avg": None,
                        "sdk_calls": len(self.sdk_log), "sdk_failed_codes": [], "fell": None, "twin": None}
        if monitor is not None and monitor.ticks:
            ok = monitor.report("sim" if sim else "robot")
            st = monitor.stats()
            health.update(joint_check=st["joint_check"], violations=st["violations"],
                          violation_kinds=st["violation_kinds"])
        if sim:
            ok = self._twin_verdict() and ok
            twin = getattr(self, "_twin_report", None)
            if twin is not None:
                health["fell"] = twin.get("fallen_at") is not None
                health["twin"] = {k: twin.get(k) for k in ("fallen_at", "pelvis_z", "fsm", "base_pose", "torque_limit_s",
                                                           "evaluation")}
                self.twin_truth = twin.get("truth")     # for trace.npz's base_true; never in the summary
        base = getattr(self, "base", None)
        if base is not None:
            print(base.summary())
        if getattr(self, "audio_calls", 0):
            print(f"audio: {self.audio_calls} call(s)")
        mic = getattr(self, "microphone", None)
        if mic is not None:
            c = mic.counts
            print(f"microphone: {c['heard']} utterance(s) heard; dropped {c['other_language']} in another language, "
                  f"{c['while_speaking']} while the robot spoke")
        failed = [e for e in self.sdk_log if e["code"] != 0]
        health["sdk_failed_codes"] = sorted({e["code"] for e in failed})
        overruns, ticks = getattr(self, "overruns", 0), getattr(self, "ticks", 0)
        health["overruns"] = overruns
        if ticks:
            fraction = overruns / ticks
            health.update(overrun_fraction=round(fraction, 4), max_tick_gap_s=round(getattr(self, "max_tick_gap", 0.0), 4),
                          timing="degraded" if fraction > limits.get("overrun_fraction_max") else "ok")
        try:
            health["load_avg"] = [round(v, 2) for v in os.getloadavg()]   # a busy machine is the usual cause
        except (AttributeError, OSError):
            pass
        self.health = health
        if self.sdk_log:
            print(f"sdk: {len(self.sdk_log)} call(s), {len(failed)} failed"
                  + (f" (codes {sorted({e['code'] for e in failed})})" if failed else ""))
        overruns = getattr(self, "overruns", 0)
        if overruns:
            print(f"robot: {overruns} tick overrun(s) > {CONTROL_DT * 1e3:.0f} ms; "
                  f"the program step is too slow for 50 Hz")
        elif not sim:
            print("robot: no tick overruns")
        return ok

    def _twin_client(self):
        client = self.link.twin_client()
        client.SetTimeout(limits.get("twin_summary_timeout_s"))
        client.Init()
        return client

    def _twin_begin(self) -> None:
        """Tell the twin the run starts here: it scores this run's success criteria and speaks its voices
        from now (a twin outlives many runs in g1 start --sim). Refused criteria end the run."""
        spec = {"success": getattr(self.args, "success", None), "voices": getattr(self.args, "voices", None) or []}
        for attempt in range(2):         # as the verdict: a loaded machine can miss one reply
            try:
                code, data = self._twin_client().Begin(spec)
            except Exception as e:
                code, data = -1, {"error": f"{type(e).__name__}: {e}"}
            if code == 0 or not sdk.is_transport(code):
                break
            print(f"twin: no answer to begin ({sdk.explain(code)}), asking again")
        if code != 0:
            why = (data or {}).get("error") if isinstance(data, dict) else None
            raise SystemExit(f"twin: refused the run's start ({why or sdk.explain(code)})")

    def _twin_verdict(self) -> bool:
        """What only the twin knows: did it fall, where did the base really go."""
        for attempt in range(2):         # a loaded machine can miss one reply; the verdict is worth a second ask
            try:
                code, report = self._twin_client().Summary()
            except Exception as e:
                code, report = -1, f"{type(e).__name__}: {e}"
            if code == 0 or not sdk.is_transport(code):
                break
            print(f"twin: no summary yet ({sdk.explain(code)}), asking again")
        if code != 0 or not isinstance(report, dict):
            print(f"twin: no summary ({sdk.explain(code) if code != -1 else report})")
            return True
        self._twin_report = report
        print(f"twin: {report['summary']}")
        if report.get("fallen_at") is not None:
            print(f"FAIL: the robot fell at t = {report['fallen_at']:.2f} s (twin time)")
            return False
        return True


# --------------------------------------------------------------------------
# g1 status: is it the link, or is the robot refusing?
# --------------------------------------------------------------------------

def probe(iface: str, seconds: float = limits.get("status_probe_s"), verbose: bool = False, factory=None, loco_cls=None,
          subscribe=None, domain: Optional[int] = None) -> dict:
    """Read-only: count LowState for ``seconds``, ask the FSM, and say which of
    the two failures it is. Never publishes to arm_sdk, never changes the FSM.
    The SDK pieces are injectable for tests."""
    domain = dds_domain(iface, domain)
    if factory is None or loco_cls is None or subscribe is None:
        link = DdsLink()
        factory = factory or (lambda: link.init(domain, iface))
        loco_cls = loco_cls or link.loco
        subscribe = subscribe or link.lowstate
    log: list = []
    out: dict = {"iface": iface, "domain": domain, "seconds": seconds}
    factory()
    health = Health()
    latest: dict = {}

    def on_state(msg):
        latest["msg"] = msg
        health.tick()

    sub = subscribe(on_state)
    try:
        loco = loco_cls()
        loco.SetTimeout(min(seconds, limits.get("rpc_timeout_s")))
        loco.Init()
        t0 = time.monotonic()
        code, fsm = sdk.call(loco, "GetFsmId", log=log, verbose=verbose)
        out["rpc"] = {"code": code, "fsm": fsm, "explain": sdk.explain(code), "elapsed_s": log[-1]["elapsed_s"]}
        while time.monotonic() - t0 < seconds:
            time.sleep(limits.get("lowstate_poll_s"))
    finally:
        # g1 start's /status runs this in the session's process, which outlives it: an open 500 Hz
        # LowState callback would starve the session's RPCs on the Jetson (3104 on every call after)
        close = getattr(sub, "Close", None)
        if close is not None:
            close()
    out["lowstate"] = {"count": health.count, "rate": health.count / seconds, "age_ms": health.age_ms()}
    msg = latest.get("msg")
    if msg is not None:
        try:
            out["lowstate"]["joint0_q"] = float(msg.motor_state[0].q)
            out["lowstate"]["battery_soc"] = int(msg.bms_state.soc)
        except Exception:
            pass
    link = health.count > 0
    if link and code == 0:
        verdict = f"link ok, FSM {sdk.fsm_name(fsm)}" + ("" if fsm in sdk.STANDING_FSMS else
                                                          " — not a standing state; --mode standing will refuse")
    elif not link and (code != 0):
        verdict = (f"no link: LowState absent in {seconds:.0f}s and RPC failed with {sdk.explain(code)} — "
                   f"check the interface ({iface}), the subnet (192.168.123.x) and that the robot's services are up")
    elif link and code != 0:
        verdict = (f"link ok ({health.count / seconds:.0f} LowState/s) but requests fail with {sdk.explain(code)}: "
                   "the service refuses — check the app, the remote's mode, and the robot's error state")
    else:
        verdict = f"RPC answers (FSM {sdk.fsm_name(fsm)}) but no LowState: the state topic is not reaching this host"
    out["verdict"] = verdict
    out["calls"] = log
    return out


def status_main(argv: list[str]) -> int:
    from g1.vlm import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(prog="g1 status", description="is the robot reachable, and what state is it in? "
                                "Read-only: no arm_sdk, no FSM change. The interface is UNITREE_IFACE (.env).")
    p.parse_args(argv)
    iface = os.environ.get("UNITREE_IFACE")
    if not iface:
        p.error("set UNITREE_IFACE=<iface or IP> in .env")
    try:
        return status_report(iface)
    except ImportError as e:
        p.error(f"unitree_sdk2py is not installed ({e})")


def status_report(iface: str, domain: Optional[int] = None) -> int:
    """Probe and print the three lines (g1 status; g1 start's /status, on the twin's iface and domain
    with --sim)."""
    seconds = limits.get("status_probe_s")
    out = probe(iface, seconds, os.environ.get("G1_VERBOSE", "") not in ("", "0"), domain=domain)
    ls = out["lowstate"]
    print(f"lowstate: {ls['count']} messages in {seconds:.0f}s on {iface} = {ls['rate']:.0f}/s"
          + (f", newest {ls['age_ms']:.0f} ms old" if ls["count"] else "")
          + (f", joint0 q {ls['joint0_q']:+.3f}" if "joint0_q" in ls else "")
          + (f", battery {ls['battery_soc']}%" if "battery_soc" in ls else ""))
    r = out["rpc"]
    print(f"rpc:      GetFsmId -> {r['explain']} in {r['elapsed_s']:.3f}s"
          + (f", FSM {sdk.fsm_name(r['fsm'])}" if r["code"] == 0 else ""))
    print(f"verdict:  {out['verdict']}")
    return 0 if out["rpc"]["code"] == 0 and out["lowstate"]["count"] else 1
