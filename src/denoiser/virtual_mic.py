"""
A microphone other programs can pick, fed with the denoised sound (live_demo.py).

Only PipeWire (most current Linux desktops) can make one without installing a driver:
pw-loopback creates a sink and a source that plays what the sink gets, and pw-cat plays
our blocks into that sink. Both run as child processes, so the microphone is gone when
they are stopped. On other systems live_demo.py sends the sound to a virtual cable the
user has installed (--send-to), which needs nothing from this file.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import torch

NODE_NAME = "enm156_denoised"
DESCRIPTION = "Denoised microphone"
TOOLS = ("pw-loopback", "pw-cat", "pw-dump", "pw-metadata")
DEFAULT_SOURCE_KEY = "default.configured.audio.source"
JSON_TYPE = "Spa:String:JSON"  # the type pactl and wpctl give the default settings
SETTLE_SECONDS = 0.6  # for PipeWire's session manager to move streams after the default changed
POLL_SECONDS = 0.2  # how often start() looks whether the microphone is there yet
LEFTOVER_HINT = f"pkill -f 'pw-loopback --name {NODE_NAME}'"
Run = Callable[..., subprocess.CompletedProcess]
Popen = Callable[..., subprocess.Popen]


def unavailable() -> str | None:
    """Why this system can't make a virtual microphone, or None if it can."""
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        return f"it needs PipeWire's tools ({', '.join(missing)} not found)"
    return None


def _nodes(graph: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in graph if str(item.get("type", "")).endswith("Node")]


def _props(item: dict[str, Any]) -> dict[str, Any]:
    return item.get("info", {}).get("props", {})


def _default_settings(graph: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The entries of PipeWire's "default" metadata that belong to no single node, by key."""
    return {entry["key"]: entry for item in graph
            if item.get("props", {}).get("metadata.name") == "default"
            for entry in item.get("metadata", []) if entry.get("subject", 0) == 0}


def _as_written(entry: dict[str, Any]) -> list[str]:
    """A metadata entry as pw-metadata's value and type arguments, to write it back as it was."""
    value, kind = entry.get("value"), entry.get("type")
    text = value if isinstance(value, str) else json.dumps(value)  # pw-dump shows JSON values parsed
    return [text, kind] if kind else [text]


def _names_ours(entry: dict[str, Any]) -> bool:
    """Whether a default-microphone setting names our microphone."""
    value = entry.get("value")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    return isinstance(value, dict) and value.get("name") == NODE_NAME


def _has_target(graph: list[dict[str, Any]], node: int) -> bool:
    """Whether something already decides where this stream connects (a session tool, the user)."""
    return any(entry.get("subject") == node and entry.get("key") in ("target.object", "target.node")
               for item in graph if item.get("props", {}).get("metadata.name") == "default"
               for entry in item.get("metadata", []))


def _own_captures(graph: list[dict[str, Any]]) -> list[int]:
    """The ids of this process's own capture streams."""
    clients = {str(item["id"]) for item in graph if str(item.get("type", "")).endswith("Client")
               and str(_props(item).get("application.process.id")) == str(os.getpid())}
    return [node["id"] for node in _nodes(graph)
            if str(_props(node).get("media.class", "")).startswith("Stream/Input/Audio")
            and str(_props(node).get("client.id")) in clients]


def feedback_through(graph: list[dict[str, Any]]) -> str | None:
    """Who feeds our microphone's sound back into this process's own capture, or None.
    That is this process itself, if its capture is connected to our microphone, or a program
    in between (an effects program, say): one that both gets our microphone's sound and
    owns the source our capture is connected to. Returns its name."""
    nodes = {node["id"]: node for node in _nodes(graph)}
    links = [(item["info"]["output-node-id"], item["info"]["input-node-id"])
             for item in graph if str(item.get("type", "")).endswith("Link")]
    ours = {node_id for node_id, node in nodes.items() if _props(node).get("node.name") == NODE_NAME}
    heard_by = {listener for source, listener in links if source in ours}
    captures = set(_own_captures(graph))
    if heard_by & captures:
        return "this script itself"
    our_sources = {source for source, listener in links if listener in captures}
    owners = {str(_props(nodes[source]).get("client.id")) for source in our_sources if source in nodes}
    clients = {str(item["id"]): _props(item) for item in graph if str(item.get("type", "")).endswith("Client")}
    for listener in heard_by:
        owner = str(_props(nodes.get(listener, {})).get("client.id"))
        if owner in owners:
            return str(clients.get(owner, {}).get("application.name") or "another program")
    return None


class VirtualMicrophone:
    """The microphone "Denoised microphone", for as long as it is started.

    write() runs on the audio thread, the rest on the key thread (and stop() also at the
    end of the run): `_io` guards the player's pipe, `_control` keeps start, stop and
    set_default from running at the same time."""

    def __init__(self, sample_rate: int, run: Run = subprocess.run, popen: Popen = subprocess.Popen,
                 report: Callable[[str], None] | None = None) -> None:
        """report(text) tells the listener about a problem that doesn't stop anything (live_demo.py
        shows it in the status); None prints it to stderr."""
        self.sample_rate = sample_rate
        self.report = report
        self.run, self.popen = run, popen
        self.loopback: subprocess.Popen | None = None
        self.player: subprocess.Popen | None = None
        self.active = False
        self.lost = False  # the player went away by itself (stopped in the background)
        self.previous_default: list[str] | None = None  # the default microphone's setting before ours
        self.is_default = False
        self.pinned: list[int] = []  # our own capture streams that were told to stay on the real microphone
        self._unsent = b""  # the rest of a sample the pipe only took in part
        self._io = threading.Lock()
        self._control = threading.RLock()

    def _dump_text(self) -> str:
        return self.run(["pw-dump"], capture_output=True, text=True, timeout=10, check=True).stdout

    def _dump(self) -> list[dict[str, Any]]:
        return json.loads(self._dump_text())

    def _exists(self) -> bool:
        """Whether both nodes are there. Looks for their names in pw-dump's text instead of
        parsing the whole graph (several ms, during which the audio thread can't run)."""
        text = self._dump_text()
        return all(re.search(rf'"node\.name":\s*"{name}"', text) for name in (f"{NODE_NAME}_sink", NODE_NAME))

    def _say(self, text: str) -> None:
        if self.report is not None:
            self.report(text)
        else:
            print(text, file=sys.stderr)

    def _check_graph_before_start(self) -> None:
        """Refuses to start next to a microphone of the same name (another run, or one left
        by a run that was killed), which our player could connect to instead of ours. A
        default that still names our microphone, left by such a run, is removed, so ours
        doesn't silently become the default when it appears."""
        graph = self._dump()
        names = {_props(node).get("node.name") for node in _nodes(graph)}
        if NODE_NAME in names or f"{NODE_NAME}_sink" in names:
            raise RuntimeError(f'"{DESCRIPTION}" already exists (another live_demo.py, or one left by a run '
                               f"that was killed); stop it first, e.g. {LEFTOVER_HINT}")
        configured = _default_settings(graph).get(DEFAULT_SOURCE_KEY)
        if configured is not None and _names_ours(configured):
            self._metadata("-d", "0", DEFAULT_SOURCE_KEY)  # the system chooses the default again
            self._say(f'The default microphone was still set to "{DESCRIPTION}" from an earlier run; '
                      "that setting is removed.")

    def start(self, wait_seconds: float = 3.0) -> None:
        """Creates the microphone and starts playing into it. Raises RuntimeError if it doesn't
        appear; whatever fails, nothing is left running."""
        sink = f'media.class=Audio/Sink node.name={NODE_NAME}_sink node.description="{DESCRIPTION} (input)"'
        source = f'media.class=Audio/Source node.name={NODE_NAME} node.description="{DESCRIPTION}"'
        with self._control:
            if self.active:
                return
            self.stop()  # what is left of a microphone whose player went away
            self.lost = False
            self._check_graph_before_start()
            self.loopback = self.popen(
                ["pw-loopback", "--name", NODE_NAME, "--channels", "1", "--channel-map", "[ MONO ]",
                 "--capture-props", sink, "--playback-props", source],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + wait_seconds
                while not self._exists():
                    if time.monotonic() > deadline or self.loopback.poll() is not None:
                        raise RuntimeError("PipeWire didn't create the virtual microphone")
                    time.sleep(POLL_SECONDS)
                player = self.popen(
                    ["pw-cat", "--playback", "--raw", "--target", f"{NODE_NAME}_sink", "--rate", str(self.sample_rate),
                     "--channels", "1", "--format", "f32", "--latency", "20ms", "-"],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)
                if hasattr(player.stdin, "fileno"):  # a full pipe drops blocks instead of holding up the sound
                    os.set_blocking(player.stdin.fileno(), False)
                with self._io:
                    self.player, self.active = player, True
            except BaseException:  # also a bad pw-dump or Ctrl-C: pw-loopback mustn't stay behind
                self.stop()
                raise

    def write(self, block: torch.Tensor) -> None:
        """Plays a block into the microphone without waiting: a block the player has no room
        for is dropped. If the player has gone, the microphone is stopped in the background."""
        data = block.clamp(-1, 1).numpy().astype("<f4").tobytes()
        gone = False
        with self._io:
            if not self.active or self.player is None or self.player.stdin is None:
                return
            missing = len(self._unsent)  # bytes the stream still needs to complete its last sample
            data = self._unsent + data
            try:
                written = self.player.stdin.write(data)  # None: the pipe is full
            except (OSError, ValueError):  # BrokenPipeError: pw-cat has ended
                self.active, self.lost, gone = False, True, True
            else:
                if written is not None:  # keep whole samples: the rest of a cut one goes first next time
                    self._unsent = data[written:written + (missing - written) % 4]
        if gone:
            threading.Thread(target=self._stop_lost, daemon=True).start()  # not on the audio thread: it waits

    def _stop_lost(self) -> None:
        with self._control:
            if self.lost:  # not started again in the meantime
                self.stop()

    def _metadata(self, *args: str) -> None:
        self.run(["pw-metadata", "-n", "default", *args], capture_output=True, timeout=10, check=True)

    def set_default(self, on: bool, settle_seconds: float = SETTLE_SECONDS) -> None:
        """Makes it the system's default microphone, or puts the one from before back.
        Raises RuntimeError if it isn't started, and, with the default left as it was, if
        that would feed the microphone its own sound (see feedback_through). If a step
        fails, what was already changed is undone before the error is raised."""
        with self._control:
            if on == self.is_default:
                return
            if not on:
                self._restore_default()
                return
            if not self.active:
                raise RuntimeError("the microphone for other programs isn't on")
            graph = self._dump()
            settings = _default_settings(graph)
            configured = settings.get(DEFAULT_SOURCE_KEY)
            # one that names our own microphone (left by an earlier run) isn't a default to put back
            self.previous_default = (_as_written(configured) if configured is not None and not _names_ours(configured)
                                     else None)
            current = settings.get("default.audio.source", {}).get("value")
            real = current.get("name") if isinstance(current, dict) else None
            # Our own capture follows the default microphone unless it is told to stay where it is
            self.pinned = [node for node in _own_captures(graph) if real and not _has_target(graph, node)]
            try:
                for node in self.pinned:
                    self._metadata(str(node), "target.object", real)
                self._metadata("0", DEFAULT_SOURCE_KEY, json.dumps({"name": NODE_NAME}), JSON_TYPE)
            except BaseException:
                self._unpin()
                raise
            self.is_default = True
            try:
                time.sleep(settle_seconds)
                culprit = feedback_through(self._dump())
            except BaseException:
                self._restore_default()
                raise
            if culprit is not None:
                self._restore_default()
                raise RuntimeError(f"{culprit} follows the default microphone, so the sound would loop: "
                                   f"choose \"{DESCRIPTION}\" in the other program instead")

    def _unpin(self) -> None:
        pinned, self.pinned = self.pinned, []
        for node in pinned:
            self._metadata("-d", str(node), "target.object")

    def _restore_default(self) -> None:
        """Puts the default from before back and lets our capture go. If the default can't be
        written, it still counts as ours (is_default), so stop() tries again."""
        try:
            if self.previous_default is not None:
                self._metadata("0", DEFAULT_SOURCE_KEY, *self.previous_default)
            else:  # there was no setting: remove ours, so the system chooses again
                self._metadata("-d", "0", DEFAULT_SOURCE_KEY)
            self.is_default = False
        finally:
            self._unpin()

    def stop(self) -> None:
        """Puts the default microphone back and removes ours. Safe to call twice, and from
        another thread than write()."""
        with self._control:
            with self._io:
                self.active = False
                processes = (self.player, self.loopback)
                self.player = self.loopback = None
                self._unsent = b""
            if self.is_default:
                try:
                    self._restore_default()
                except Exception as error:  # noqa: BLE001  the microphone still has to be removed
                    # stopping goes on, so the microphone is still removed, but the listener has to know
                    self._say(f"Couldn't put the default microphone back ({error}); "
                              "choose it again in the sound settings.")
                    self.is_default = False
            for process in processes:
                if process is None:
                    continue
                if process.stdin is not None:
                    process.stdin.close()
                if process.poll() is not None:
                    continue
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
