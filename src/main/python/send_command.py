#!/usr/bin/env python3
"""Send commands to the Ripple tracking server via TCP or Unix sockets.

This script is a simple wrapper that takes command-line arguments,
constructs a JSON request, and sends it to the server.

Usage:
    python send_command.py <command> [--option value ...]

Examples:
    python send_command.py ping
    python send_command.py compute_flow --tiff video.tif --output-dir ./output
    python send_command.py track_seed --tiff video.tif --seed-x 100 --seed-y 200 --seed-frame 0
"""

import argparse
import json
import os
import re
import socket
import sys

# Default connection settings
DEFAULT_TCP_HOST = "127.0.0.1"
DEFAULT_TCP_PORT = 9876
DEFAULT_SOCKET_PATH = "/tmp/ripple-env.sock"

CONNECT_TIMEOUT_S = 30

SERVER_STOPPED_MESSAGE = (
    "The tracking engine stopped before it finished this request. This usually means "
    "the computer ran out of memory. Use Tools > Split video into clips to make more, "
    "shorter clips (or raise Downsample in Advanced Settings), then try again."
)


def _is_text(key: str) -> bool:
    """Keys whose values are names or paths and are never read as numbers or booleans."""
    return (key in ("video_name", "method", "correction_method", "anchors", "anchors_bundle",
                    "tiff", "input", "output")
            or key.endswith("_path") or key.endswith("_dir"))


def _exchange(sock, address, command: dict) -> dict:
    """Send one JSON request and read the reply."""
    sock.settimeout(CONNECT_TIMEOUT_S)
    sock.connect(address)
    # Send JSON with trailing newline (protocol delimiter)
    sock.sendall(json.dumps(command).encode('utf-8') + b"\n")
    try:
        sock.shutdown(socket.SHUT_WR)
    except OSError:
        pass  # macOS: the engine has answered and closed already; the reply is still there

    # Optical flow for a long clip can run well past 10 minutes, so wait without a
    # limit. A server that exits closes the connection, so this cannot hang on it.
    sock.settimeout(None)
    response_data = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response_data += chunk
    except (ConnectionResetError, ConnectionAbortedError):
        # Windows reports a killed server as a reset rather than a clean close.
        if not response_data:
            return {"status": "error", "message": SERVER_STOPPED_MESSAGE}
        raise

    if response_data:
        return json.loads(response_data.decode('utf-8'))
    # The server closes the socket without a reply only when its process dies,
    # most often because the operating system killed it for using too much RAM.
    return {"status": "error", "message": SERVER_STOPPED_MESSAGE}


def send_tcp_command(host: str, port: int, command: dict) -> dict:
    """Send command to server via TCP socket."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        return _exchange(sock, (host, port), command)
    finally:
        sock.close()


def send_unix_command(socket_path: str, command: dict) -> dict:
    """Send command to server via Unix socket."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        return _exchange(sock, socket_path, command)
    finally:
        sock.close()


def _env_truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def send_command(
    command: dict,
    use_tcp: bool = None,
    tcp_host: str = None,
    tcp_port: int = None,
    socket_path: str = None,
) -> dict:
    """Send command to server, choosing TCP or Unix socket.

    Auto-selection order (most explicit wins):
    1) Function arg `use_tcp`
    2) Env `RIPPLE_TRANSPORT` in {tcp, unix}
    3) Env `RIPPLE_USE_TCP` truthy -> TCP
    4) Presence of `SOCKET_HOST`/`SOCKET_PORT` -> TCP
    5) Presence of `SOCKET_PATH` -> Unix
    6) Platform default (Windows -> TCP; others -> Unix)
    """

    if use_tcp is None:
        transport = os.environ.get("RIPPLE_TRANSPORT", "").strip().lower()
        if transport in {"tcp", "inet"}:
            use_tcp = True
        elif transport in {"unix", "uds", "socket"}:
            use_tcp = False
        elif _env_truthy(os.environ.get("RIPPLE_USE_TCP", "")):
            use_tcp = True
        elif os.environ.get("SOCKET_HOST") is not None or os.environ.get("SOCKET_PORT") is not None:
            use_tcp = True
        elif os.environ.get("SOCKET_PATH") is not None:
            use_tcp = False
        else:
            use_tcp = sys.platform == "win32"

    if use_tcp:
        host = tcp_host or os.environ.get("SOCKET_HOST", DEFAULT_TCP_HOST)
        port = tcp_port or int(os.environ.get("SOCKET_PORT", DEFAULT_TCP_PORT))
        return send_tcp_command(host, port, command)

    path = socket_path or os.environ.get("SOCKET_PATH", DEFAULT_SOCKET_PATH)
    return send_unix_command(path, command)


def parse_args():
    """Parse command-line arguments into a command dictionary.

    Supports optional connection flags (consumed locally, not sent to server):
      --tcp / --unix
      --tcp-host HOST
      --tcp-port PORT
      --socket-path PATH
    """
    if len(sys.argv) < 2:
        print("Usage: send_command.py <command> [--option value ...]", file=sys.stderr)
        print("Commands: ping, stop, compute_flow, track_seed, track_anchors, etc.", file=sys.stderr)
        sys.exit(1)

    command_name = sys.argv[1]
    
    # Command name translation: Java uses different command names than server
    command_translation = {
        "track_seed": "propagate_track",
        "track_anchors": "optimize_track",  # singular - uses anchors parameter
    }
    command_name = command_translation.get(command_name, command_name)
    
    # Build command dict from remaining arguments
    command = {"command": command_name}

    # Connection overrides (not part of the command payload)
    conn = {
        "use_tcp": None,
        "tcp_host": None,
        "tcp_port": None,
        "socket_path": None,
    }
    
    # Parameter name translation: CLI argument name -> server expected name
    # The Java code uses --tiff but the Python server expects video_path
    param_translation = {
        "tiff": "video_path",
        "output_dir": "output_path",
        "flow_method": "method",
        "force_recompute": "force_recompute",
        "working_width": "target_width",
        "working_height": "target_height",
        "dis_downsample_factor": "downsample_factor",
    }
    
    # Parse --key value pairs
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")  # Convert --output-dir to output_dir

            # Connection flags (consume and do not add to payload)
            if key in {"tcp", "use_tcp"}:
                conn["use_tcp"] = True
                i += 1
                continue
            if key in {"unix", "use_unix"}:
                conn["use_tcp"] = False
                i += 1
                continue
            if key == "tcp_host":
                if i + 1 >= len(args):
                    print("[ERROR] --tcp-host requires a value", file=sys.stderr)
                    sys.exit(1)
                conn["tcp_host"] = args[i + 1]
                i += 2
                continue
            if key == "tcp_port":
                if i + 1 >= len(args):
                    print("[ERROR] --tcp-port requires a value", file=sys.stderr)
                    sys.exit(1)
                try:
                    conn["tcp_port"] = int(args[i + 1])
                except ValueError:
                    print("[ERROR] --tcp-port must be an integer", file=sys.stderr)
                    sys.exit(1)
                i += 2
                continue
            if key in {"socket_path", "socket"}:
                if i + 1 >= len(args):
                    print("[ERROR] --socket-path requires a value", file=sys.stderr)
                    sys.exit(1)
                conn["socket_path"] = args[i + 1]
                i += 2
                continue

            # Apply parameter translation
            key = param_translation.get(key, key)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                value = args[i + 1]
                # Names and paths are text: a video named 007.tif or true.tif keeps its name.
                if _is_text(key):
                    pass
                elif value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False
                else:
                    try:
                        # Try int first
                        value = int(value)
                    except ValueError:
                        try:
                            # Then float
                            value = float(value)
                        except ValueError:
                            pass  # Keep as string
                command[key] = value
                i += 2
            else:
                # Flag without value, treat as boolean True
                command[key] = True
                i += 1
        else:
            i += 1
    
    # Route compute_flow to the engine's handler for the chosen method
    # (DIS by default; DIS Ultrafast with --flow-method dis_fast).
    if command.get("command") == "compute_flow":
        method = str(command.get("method", "dis"))
        routes = {"dis": "compute_dis_flow", "dis_fast": "compute_dis_fast_flow"}
        if method not in routes:
            raise ValueError(f"Unknown flow method '{method}'. Use dis or dis_fast.")
        command["command"] = routes[method]

    # Post-processing: allow load_flow to work with either:
    #  1) explicit --flow-path
    #  2) an output directory + video name + method (choose newest matching cache file)
    if command.get("command") == "load_flow" and "flow_path" not in command:
        output_path = command.get("output_path")
        video_path = command.get("video_path")
        video_name = command.get("video_name")
        method = str(command.get("method", "dis"))
        target_w = command.get("target_width")
        target_h = command.get("target_height")

        # Derive a base name if not provided
        if not video_name and isinstance(video_path, str) and video_path:
            video_name = os.path.splitext(os.path.basename(video_path))[0]

        if not output_path or not video_name:
            raise ValueError("load_flow requires --flow-path OR (--output-dir and --video-name/--tiff)")

        if not os.path.isdir(output_path):
            raise ValueError(f"--output-dir must be a directory for load_flow inference: {output_path}")

        prefix = f"{video_name}_{method}"
        suffix = "_optical_flow.npz"

        candidates = []
        try:
            for name in os.listdir(output_path):
                if not (name.startswith(prefix) and name.endswith(suffix)):
                    continue
                full = os.path.join(output_path, name)
                if not os.path.isfile(full):
                    continue
                candidates.append(full)
        except OSError as e:
            raise ValueError(f"Failed to scan output dir for cached flows: {e}")

        if target_w and target_h:
            # Prefer exact resolution-tagged caches first: _{W}x{H}_
            tag = f"_{int(target_w)}x{int(target_h)}_"
            tagged = [p for p in candidates if tag in os.path.basename(p)]
            if tagged:
                candidates = tagged

        frame_start = command.get("frame_start")
        frame_end = command.get("frame_end")
        if frame_start is not None and frame_end is not None:
            token = f"_f{int(frame_start)}-{int(frame_end)}_"
            candidates = [path for path in candidates if token in os.path.basename(path)]
        else:
            candidates = [
                path for path in candidates
                if re.search(r"_f\d+-\d+_", os.path.basename(path)) is None
            ]

        if not candidates:
            raise ValueError(
                f"No cached flow files found for method={method} in {output_path}. "
                "Compute flow first or pass --flow-path explicitly."
            )

        # Newest file wins
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        command["flow_path"] = candidates[0]
    
    # Resolve payload files locally and fail before contacting the server if the
    # file is missing or malformed. Sending a path string conceals the real error.
    if "anchors" in command:
        anchors_path = command["anchors"]
        with open(anchors_path, "r", encoding="utf-8") as handle:
            anchors = json.load(handle)
        if not isinstance(anchors, list) or not anchors:
            raise ValueError("anchors file must contain a non-empty array")
        command["anchors"] = anchors

    if "anchors_bundle" in command:
        bundle_path = command.pop("anchors_bundle")
        with open(bundle_path, "r", encoding="utf-8") as handle:
            bundle = json.load(handle)
        tracks = bundle.get("tracks") if isinstance(bundle, dict) else bundle
        if not isinstance(tracks, list) or not tracks:
            raise ValueError("anchors bundle must contain a non-empty 'tracks' array")
        command["tracks"] = tracks

    return command, conn


def main():
    try:
        command, conn = parse_args()
        response = send_command(
            command,
            use_tcp=conn.get("use_tcp"),
            tcp_host=conn.get("tcp_host"),
            tcp_port=conn.get("tcp_port"),
            socket_path=conn.get("socket_path"),
        )
        
        # Print response as JSON
        print(json.dumps(response, indent=2))
        
        # Exit with appropriate code
        if response.get("status") == "ok":
            sys.exit(0)
        else:
            sys.exit(1)
            
    except ConnectionRefusedError:
        print(json.dumps({
            "status": "error", 
            "message": "Connection refused. Is the server running?"
        }), file=sys.stderr)
        sys.exit(1)
    except socket.timeout:
        print(json.dumps({
            "status": "error",
            "message": "Connection timed out"
        }), file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(json.dumps({
            "status": "error",
            "message": str(e)
        }), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
