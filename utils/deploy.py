"""
**This file is NOT part of core CARIS code.**

Ad-hoc helper script for deploying CARIS to an Azure VM.

Review commands and environment-specific settings before use.
"""


import dataclasses
import getpass
import json
import os
import shlex
import socket
import sys
import time
import uuid
import zipfile
from typing import Optional

import paramiko

APP_USER = "flaskapp"
APP_MODULE = "backend.entrypoint"
MEDIA_GATEWAY_MODULE = "backend.voice_media_gateway"
SUPERVISOR_MODULE = "utils.process_supervisor"
SUPERVISOR_PROCESS_PATTERN = r"utils[.]process_supervisor"
PROCESS_PATTERN = r"backend[.]entrypoint"
MEDIA_GATEWAY_PROCESS_PATTERN = r"backend[.]voice_media_gateway"
SUPERVISED_CHILD_PROCESS_PATTERNS = (
    ("Flask app", PROCESS_PATTERN),
    ("ACS media gateway", MEDIA_GATEWAY_PROCESS_PATTERN),
)
NGINX_LIMITS_PATH = "/etc/nginx/conf.d/caris_limits.conf"
NGINX_LIMITS_CONTENT = (
    "# Managed by the CARIS deployment helper.\n"
    "client_max_body_size 30m;\n"
)
PROTECTED_TOP_LEVEL_NAMES = {".env", ".local", ".venv"}
SKIP_ZIP_NAMES = {"__MACOSX", ".DS_Store"}
DEPLOY_INTERNAL_PREFIXES = (".deploy_stage_", ".deploy_backup_")
REQUIRED_DEPLOY_PATHS = (
    "pyproject.toml",
    "backend/entrypoint.py",
    "backend/voice_media_gateway.py",
    "utils/process_supervisor.py",
    "cache/rag.sqlite3",
    "rag_docs/manifest.json",
)
UV_INSTALL_URL = "https://astral.sh/uv/install.sh"
UV_LOOKUP_SCRIPT = """
uv_bin=$(command -v uv || true)
if [ -z "$uv_bin" ] && [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
fi
if [ -z "$uv_bin" ]; then
    echo "uv is not installed. Run the menu's uv install/check option first." >&2
    exit 1
fi
"""

CONNECT_TIMEOUT_SECONDS = 15
AUTH_TIMEOUT_SECONDS = 20
BANNER_TIMEOUT_SECONDS = 20
OPEN_SESSION_TIMEOUT_SECONDS = 15
DEFAULT_COMMAND_TIMEOUT_SECONDS = 60
LONG_COMMAND_TIMEOUT_SECONDS = 15 * 60
PROCESS_STOP_GRACE_SECONDS = 50
STOP_TIMEOUT_SECONDS = 65
START_VERIFY_SECONDS = 10
SUPERVISED_CHILD_VERIFY_SECONDS = 60
SUPERVISED_CHILD_VERIFY_INTERVAL_SECONDS = 2
SUPERVISED_CHILD_STABILITY_SECONDS = 10
REBOOT_REQUEST_TIMEOUT_SECONDS = 10
REBOOT_WAIT_TIMEOUT_SECONDS = 5 * 60
REBOOT_RETRY_SECONDS = 10
MAX_CAPTURE_BYTES = 4 * 1024 * 1024
LOG_TAIL_LINES = 300
LIVE_LOG_INITIAL_LINES = 120


def q(value):
    return shlex.quote(str(value))


def clear_terminal():
    os.system("cls" if os.name == "nt" else "clear")


def pause_for_menu():
    input("\nPress Enter to return to the menu...")


def _zip_entry_is_symlink(info):
    mode = info.external_attr >> 16
    return (mode & 0o170000) == 0o120000


def _normalized_zip_parts(info):
    name = info.filename

    if not name:
        return None

    if chr(92) in name or name.startswith("/"):
        raise ValueError(f"unsafe zip path: {name!r}")

    normalized = name.rstrip("/")

    if not normalized:
        return None

    parts = tuple(normalized.split("/"))

    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe zip path: {name!r}")

    if _zip_entry_is_symlink(info):
        raise ValueError(f"refusing to deploy symlink from zip: {name!r}")

    if any(part in SKIP_ZIP_NAMES for part in parts):
        return None

    return parts


def _payload_file_entries(zf):
    entries = []

    for info in zf.infolist():
        parts = _normalized_zip_parts(info)
        if parts is not None:
            entries.append((info, parts))

    if not entries:
        raise ValueError("zip file is empty")

    top_names = {parts[0] for _, parts in entries}
    payload_prefix = None

    if len(top_names) == 1:
        only_top = next(iter(top_names))
        has_top_level_file = any(len(parts) == 1 and not info.is_dir() for info, parts in entries)
        if not has_top_level_file:
            payload_prefix = only_top

    file_entries = {}

    for info, parts in entries:
        rel_parts = parts[1:] if payload_prefix else parts

        if not rel_parts:
            continue

        top_name = rel_parts[0]

        if top_name in PROTECTED_TOP_LEVEL_NAMES:
            continue

        if any(top_name.startswith(prefix) for prefix in DEPLOY_INTERNAL_PREFIXES):
            raise ValueError(f"zip contains reserved deploy path: {top_name!r}")

        if not info.is_dir():
            file_entries["/".join(rel_parts)] = info

    if not file_entries:
        raise ValueError("zip did not contain any deployable files")

    return payload_prefix, file_entries


def _zip_file_starts_with(zf, info, prefix):
    with zf.open(info) as fp:
        return fp.read(len(prefix)) == prefix


def validate_deploy_zip(zip_path):
    errors = []

    try:
        with zipfile.ZipFile(zip_path) as zf:
            payload_prefix, file_entries = _payload_file_entries(zf)

            for required_path in REQUIRED_DEPLOY_PATHS:
                if required_path not in file_entries:
                    errors.append(f"missing required file: {required_path}")

            manifest_info = file_entries.get("rag_docs/manifest.json")
            manifest = None

            if manifest_info is not None:
                try:
                    with zf.open(manifest_info) as fp:
                        manifest = json.load(fp)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    errors.append(f"rag_docs/manifest.json is invalid JSON: {exc}")

                if manifest is not None and not isinstance(manifest, list):
                    errors.append("rag_docs/manifest.json must contain a JSON list")
                    manifest = None

            reported_pdf_paths = set()

            if manifest is not None:
                for idx, item in enumerate(manifest):
                    if not isinstance(item, dict):
                        errors.append(f"manifest entry {idx} is not an object")
                        continue

                    filename = item.get("filename")

                    if not isinstance(filename, str) or not filename.strip():
                        errors.append(f"manifest entry {idx} has no filename")
                        continue

                    if (
                        "/" in filename
                        or chr(92) in filename
                        or filename in {".", ".."}
                        or filename.strip() != filename
                    ):
                        errors.append(f"manifest entry {idx} has unsafe filename: {filename!r}")
                        continue

                    if not filename.lower().endswith(".pdf"):
                        errors.append(f"manifest entry {idx} is not a PDF: {filename!r}")
                        continue

                    pdf_path = f"rag_docs/{filename}"
                    pdf_info = file_entries.get(pdf_path)

                    if pdf_info is None:
                        errors.append(f"manifest PDF is missing: {pdf_path}")
                        reported_pdf_paths.add(pdf_path)
                        continue

                    if pdf_info.file_size < 5:
                        errors.append(f"manifest PDF is too small to be valid: {pdf_path}")
                        reported_pdf_paths.add(pdf_path)
                        continue

                    if not _zip_file_starts_with(zf, pdf_info, b"%PDF-"):
                        errors.append(f"manifest PDF does not start with %PDF-: {pdf_path}")
                        reported_pdf_paths.add(pdf_path)

            for path, info in file_entries.items():
                if path.startswith("rag_docs/") and path.lower().endswith(".pdf"):
                    if path in reported_pdf_paths:
                        continue

                    if info.file_size < 5:
                        errors.append(f"RAG PDF is too small to be valid: {path}")
                    elif not _zip_file_starts_with(zf, info, b"%PDF-"):
                        errors.append(f"RAG PDF does not start with %PDF-: {path}")

    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        errors.append(str(exc))

    if errors:
        print("Deploy zip validation failed:")
        for error in errors[:20]:
            print(f"- {error}")
        if len(errors) > 20:
            print(f"- ... and {len(errors) - 20} more error(s)")
        return False

    if payload_prefix: # type: ignore
        print(f"Deploy zip validation OK. Payload root: {payload_prefix}/")
    else:
        print("Deploy zip validation OK.")

    return True


def prompt_deploy_zip_path():
    zip_path = input("Enter path to .zip file: ").strip()
    zip_path = os.path.abspath(os.path.expanduser(zip_path))

    if not os.path.isfile(zip_path):
        print(f"Error: {zip_path} not found or is not a file.")
        return None

    if not zipfile.is_zipfile(zip_path):
        print(f"Error: {zip_path} is not a valid zip file.")
        return None

    if not validate_deploy_zip(zip_path):
        return None

    return zip_path


@dataclasses.dataclass
class RemoteContext:
    username: str
    uid: int
    sudo_password: Optional[str] = None

    @property
    def is_root(self):
        return self.uid == 0

    @property
    def uses_sudo(self):
        return not self.is_root


@dataclasses.dataclass
class CommandResult:
    status: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def ok(self):
        return self.status == 0 and not self.timed_out


REMOTE_CONTEXT: Optional[RemoteContext] = None


class ConfirmAddPolicy(paramiko.MissingHostKeyPolicy):
    def __init__(self, known_hosts_path):
        self.known_hosts_path = known_hosts_path

    def missing_host_key(self, client, hostname, key):
        fingerprint = ":".join(f"{byte:02x}" for byte in key.get_fingerprint())
        print(f"Unknown SSH host key for {hostname}:")
        print(f"  {key.get_name()} {fingerprint}")
        answer = input("Trust this host key and continue? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            raise paramiko.SSHException("Host key was not trusted.")

        client._host_keys.add(hostname, key.get_name(), key) # type: ignore
        if self.known_hosts_path:
            os.makedirs(os.path.dirname(self.known_hosts_path), exist_ok=True)
            client.save_host_keys(self.known_hosts_path)


def _append_limited(buffer, data, limit):
    if not data:
        return False

    truncated = False
    overflow = len(buffer) + len(data) - limit
    if overflow > 0:
        truncated = True
        if overflow >= len(buffer):
            buffer.clear()
            data = data[-limit:]
        else:
            del buffer[:overflow]

    buffer.extend(data)
    return truncated


def _decode(buffer, truncated):
    text = bytes(buffer).decode("utf-8", errors="replace").rstrip("\n")
    if truncated:
        return "[... output truncated; showing tail ...]\n" + text
    return text


def run_remote(
    ssh,
    command,
    timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS,
    max_capture_bytes=MAX_CAPTURE_BYTES,
    input_data=None,
):
    """
    Execute one remote command safely.

    Important: this drains stdout/stderr before recv_exit_status(). Calling
    recv_exit_status() first can hang in Paramiko if the remote output fills
    the SSH channel window.
    """
    transport = ssh.get_transport()
    if transport is None or not transport.is_active():
        raise RuntimeError("SSH transport is not active.")

    channel = transport.open_session(timeout=OPEN_SESSION_TIMEOUT_SECONDS)
    stdout_buffer = bytearray()
    stderr_buffer = bytearray()
    stdout_truncated = False
    stderr_truncated = False
    started = time.monotonic()

    try:
        channel.set_combine_stderr(False)
        channel.exec_command(command)

        if input_data is not None:
            if isinstance(input_data, str):
                input_data = input_data.encode("utf-8")
            if input_data:
                channel.sendall(input_data)
            channel.shutdown_write()

        def drain_ready():
            nonlocal stdout_truncated, stderr_truncated
            made_progress = False

            while channel.recv_ready():
                stdout_truncated |= _append_limited(
                    stdout_buffer,
                    channel.recv(65536),
                    max_capture_bytes,
                )
                made_progress = True

            while channel.recv_stderr_ready():
                stderr_truncated |= _append_limited(
                    stderr_buffer,
                    channel.recv_stderr(65536),
                    max_capture_bytes,
                )
                made_progress = True

            return made_progress

        while True:
            made_progress = drain_ready()

            if channel.exit_status_ready():
                drain_ready()
                status = channel.recv_exit_status()
                return CommandResult(
                    status=status,
                    stdout=_decode(stdout_buffer, stdout_truncated),
                    stderr=_decode(stderr_buffer, stderr_truncated),
                    stdout_truncated=stdout_truncated,
                    stderr_truncated=stderr_truncated,
                )

            if timeout is not None and time.monotonic() - started > timeout:
                msg = f"\n[TIMEOUT after {timeout} seconds; SSH channel closed]\n".encode()
                stderr_truncated |= _append_limited(stderr_buffer, msg, max_capture_bytes)
                channel.close()
                return CommandResult(
                    status=None,
                    stdout=_decode(stdout_buffer, stdout_truncated),
                    stderr=_decode(stderr_buffer, stderr_truncated),
                    timed_out=True,
                    stdout_truncated=stdout_truncated,
                    stderr_truncated=stderr_truncated,
                )

            if not made_progress:
                time.sleep(0.05)

    finally:
        try:
            channel.close()
        except Exception:
            pass


def run_streaming_remote(ssh, command, input_data=None):
    """
    Execute one remote command and stream stdout/stderr until it exits.

    Returns the remote exit status. If interrupted locally, closes the SSH
    channel and returns None so the caller can return to the menu.
    """
    transport = ssh.get_transport()
    if transport is None or not transport.is_active():
        raise RuntimeError("SSH transport is not active.")

    channel = transport.open_session(timeout=OPEN_SESSION_TIMEOUT_SECONDS)

    try:
        channel.set_combine_stderr(False)
        channel.exec_command(command)

        if input_data is not None:
            if isinstance(input_data, str):
                input_data = input_data.encode("utf-8")
            if input_data:
                channel.sendall(input_data)
            channel.shutdown_write()

        def drain_ready():
            made_progress = False

            while channel.recv_ready():
                text = channel.recv(65536).decode("utf-8", errors="replace")
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                made_progress = True

            while channel.recv_stderr_ready():
                text = channel.recv_stderr(65536).decode("utf-8", errors="replace")
                if text:
                    sys.stderr.write(text)
                    sys.stderr.flush()
                made_progress = True

            return made_progress

        while True:
            made_progress = drain_ready()

            if channel.exit_status_ready():
                drain_ready()
                return channel.recv_exit_status()

            if not made_progress:
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopping live log tail...")
        channel.close()
        return None
    finally:
        try:
            channel.close()
        except Exception:
            pass


def root_shell_command(cmd):
    script = "set -Eeuo pipefail\n" + cmd
    return f"bash -lc {q(script)}"


def sudo_shell_command(cmd, sudo_user=None, password_required=False):
    script = "set -Eeuo pipefail\n" + cmd
    args = ["sudo"]

    if password_required:
        args.extend(["-S", "-p", ""])
    else:
        args.append("-n")

    args.append("-H")

    if sudo_user is not None:
        args.extend(["-u", sudo_user])

    args.extend(["bash", "-lc", script])
    return " ".join(q(arg) for arg in args)


def flaskapp_shell_command(cmd):
    script = "set -Eeuo pipefail\n" + cmd
    return f"su -s /bin/bash - {q(APP_USER)} -c {q(script)}"


def _sudo_input(context):
    if context.sudo_password is None:
        return None
    return context.sudo_password + "\n"


def _require_remote_context():
    if REMOTE_CONTEXT is None:
        raise RuntimeError("Remote privilege mode has not been initialized.")
    return REMOTE_CONTEXT


def _root_command_for_context(cmd):
    context = _require_remote_context()

    if context.is_root:
        return root_shell_command(cmd), None

    return (
        sudo_shell_command(
            cmd,
            password_required=context.sudo_password is not None,
        ),
        _sudo_input(context),
    )


def _flaskapp_command_for_context(cmd):
    context = _require_remote_context()

    if context.is_root:
        return flaskapp_shell_command(cmd), None

    return (
        sudo_shell_command(
            cmd,
            sudo_user=APP_USER,
            password_required=context.sudo_password is not None,
        ),
        _sudo_input(context),
    )


def _handle_result(result, logical_cmd, abort_on_fail, return_output):
    status = -1 if result.status is None else result.status

    if (result.timed_out or status != 0) and abort_on_fail:
        if result.timed_out:
            print(f"Command timed out:\n{logical_cmd}")
        else:
            print(f"Command failed with status {status}:\n{logical_cmd}")

        if result.stdout:
            print(f"Output:\n{result.stdout}")
        if result.stderr:
            print(f"Error output:\n{result.stderr}")

        print("Aborting current operation.")

    if return_output:
        return status, result.stdout, result.stderr

    return result.ok


def run_root(ssh, cmd, abort_on_fail=True, return_output=False, timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS):
    command, input_data = _root_command_for_context(cmd)
    result = run_remote(ssh, command, timeout=timeout, input_data=input_data)
    return _handle_result(result, cmd, abort_on_fail, return_output)


def run_as_flaskapp(ssh, cmd, abort_on_fail=True, return_output=False, timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS):
    command, input_data = _flaskapp_command_for_context(cmd)
    result = run_remote(ssh, command, timeout=timeout, input_data=input_data)
    return _handle_result(result, cmd, abort_on_fail, return_output)


def _read_remote_identity(ssh):
    result = run_remote(ssh, root_shell_command("id -un\nid -u"), timeout=10)

    if not result.ok:
        if result.stdout:
            print(f"Identity check output:\n{result.stdout}")
        if result.stderr:
            print(f"Identity check error output:\n{result.stderr}")
        return None

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]

    if len(lines) < 2:
        print("Could not determine remote SSH user identity.")
        if result.stdout:
            print(f"Identity check output:\n{result.stdout}")
        return None

    try:
        uid = int(lines[-1])
    except ValueError:
        print(f"Could not parse remote uid from: {lines[-1]!r}")
        return None

    return lines[-2], uid


def _sudo_can_run_root(ssh, sudo_password):
    command = sudo_shell_command(
        'test "$(id -u)" -eq 0',
        password_required=sudo_password is not None,
    )
    input_data = None if sudo_password is None else sudo_password + "\n"
    result = run_remote(
        ssh,
        command,
        timeout=10,
        max_capture_bytes=64 * 1024,
        input_data=input_data,
    )
    return result.ok, result


def configure_remote_context(ssh, ssh_user, ssh_password):
    global REMOTE_CONTEXT

    print("Checking remote privilege mode...")

    identity = _read_remote_identity(ssh)
    if identity is None:
        return False

    username, uid = identity

    if uid == 0:
        REMOTE_CONTEXT = RemoteContext(username=username, uid=uid)
        print("Remote privilege mode: connected directly as root.\n")
        return True

    print(f"Connected as {username!r} (uid {uid}); checking sudo access...")

    ok, passwordless_result = _sudo_can_run_root(ssh, None)
    if ok:
        REMOTE_CONTEXT = RemoteContext(username=username, uid=uid)
        print("Remote privilege mode: sudo without a password.\n")
        return True

    if ssh_password:
        print("Passwordless sudo is unavailable; trying the SSH password for sudo...")
        ok, password_result = _sudo_can_run_root(ssh, ssh_password)
        if ok:
            REMOTE_CONTEXT = RemoteContext(
                username=username,
                uid=uid,
                sudo_password=ssh_password,
            )
            print("Remote privilege mode: sudo with password.\n")
            return True

        if password_result.stderr:
            print(f"Sudo check error output:\n{password_result.stderr}")

    while True:
        sudo_password = getpass.getpass(
            f"Enter sudo password for {username or ssh_user} (leave blank to abort): "
        )

        if not sudo_password:
            print(
                "Root privileges are required. Connect as root, use a "
                "passwordless-sudo account, or provide a valid sudo password."
            )
            if passwordless_result.stderr:
                print(f"Initial sudo check error output:\n{passwordless_result.stderr}")
            return False

        ok, result = _sudo_can_run_root(ssh, sudo_password)
        if ok:
            REMOTE_CONTEXT = RemoteContext(
                username=username,
                uid=uid,
                sudo_password=sudo_password,
            )
            print("Remote privilege mode: sudo with password.\n")
            return True

        print("Sudo authentication failed or sudo is not available.")
        if result.stderr:
            print(f"Sudo check error output:\n{result.stderr}")


def preflight(ssh):
    print("Running remote preflight checks...")

    checks = [
        ("root privileges available", 'test "$(id -u)" -eq 0'),
        (f"user {APP_USER!r} exists", f"id {q(APP_USER)} >/dev/null"),
        ("bash exists", "command -v bash >/dev/null"),
        ("python3 exists", "command -v python3 >/dev/null"),
    ]

    for label, cmd in checks:
        ok = run_root(ssh, cmd, abort_on_fail=False, timeout=10)
        if not ok:
            print(f"Preflight failed: {label}.")
            if label == "root privileges available":
                print(
                    "This script must run remote root commands. Connect as "
                    "root or use an SSH user with working sudo access."
                )
            return False

    print("Preflight OK.\n")
    return True


def get_running_processes(ssh, pattern=PROCESS_PATTERN):
    cmd = f"pgrep -u {q(APP_USER)} -af {q(pattern)} || true"
    status, out, err = run_root(
        ssh,
        cmd,
        abort_on_fail=False,
        return_output=True,
        timeout=15,
    )
    return out.strip()


def check_status(ssh):
    print("Checking CARIS service status...")
    services = (
        ("CARIS supervisor", SUPERVISOR_PROCESS_PATTERN),
        ("Flask app", PROCESS_PATTERN),
        ("ACS media gateway", MEDIA_GATEWAY_PROCESS_PATTERN),
    )
    for label, pattern in services:
        out = get_running_processes(ssh, pattern)
        if out:
            print(f"{label}: RUNNING")
            print(out)
        else:
            print(f"{label}: STOPPED")


def read_remote_boot_id(ssh):
    try:
        result = run_remote(
            ssh,
            root_shell_command("cat /proc/sys/kernel/random/boot_id"),
            timeout=5,
            max_capture_bytes=1024,
        )
    except (EOFError, OSError, socket.error, paramiko.SSHException):
        return None

    if not result.ok:
        return None

    boot_id = result.stdout.strip()
    return boot_id or None


def _supervised_child_processes(ssh):
    return tuple(
        (label, get_running_processes(ssh, pattern))
        for label, pattern in SUPERVISED_CHILD_PROCESS_PATTERNS
    )


def _missing_supervised_children(ssh):
    return [
        label
        for label, process_output in _supervised_child_processes(ssh)
        if not process_output
    ]


def _supervised_child_identity(child_processes):
    return tuple(
        (label, process_output)
        for label, process_output in child_processes
        if process_output
    )


def _supervised_children_running(ssh):
    """Return whether both supervisor-managed services are currently alive."""
    missing = _missing_supervised_children(ssh)
    if missing:
        print(
            "Supervisor is running, but these managed services are not: "
            + ", ".join(missing)
        )
        return False
    return True


def _wait_for_supervised_children(ssh):
    """Require both managed services to remain alive for a stability window."""
    deadline = time.monotonic() + SUPERVISED_CHILD_VERIFY_SECONDS
    healthy_since = None
    healthy_identity = None
    while True:
        if not get_running_processes(ssh, SUPERVISOR_PROCESS_PATTERN):
            print("CARIS supervisor exited during the child-startup check.")
            return False
        child_processes = _supervised_child_processes(ssh)
        missing = [
            label
            for label, process_output in child_processes
            if not process_output
        ]
        if not missing:
            now = time.monotonic()
            child_identity = _supervised_child_identity(child_processes)
            if (
                healthy_since is None
                or healthy_identity != child_identity
                or len(child_identity) != len(SUPERVISED_CHILD_PROCESS_PATTERNS)
            ):
                healthy_since = now
                healthy_identity = child_identity
            if now - healthy_since >= SUPERVISED_CHILD_STABILITY_SECONDS:
                return True
        else:
            # A child that appears briefly and then crashes has not demonstrated a
            # healthy release. Require a fresh uninterrupted stability window after
            # the supervisor restarts it.
            healthy_since = None
            healthy_identity = None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if missing:
                print(
                    "Supervisor is running, but these managed services did not "
                    "start before the deadline: " + ", ".join(missing)
                )
            else:
                print(
                    "Both managed services became visible but did not remain "
                    "continuously healthy for the required stability window."
                )
            return False
        time.sleep(min(SUPERVISED_CHILD_VERIFY_INTERVAL_SECONDS, remaining))


def _start_background_module(
    ssh,
    *,
    label,
    module,
    pattern,
    log_file,
    pid_file,
    append_log=True,
):
    print(f"Starting {label}...")

    already_running = get_running_processes(ssh, pattern)
    if already_running:
        print(f"{label} already appears to be running:")
        print(already_running)
        return True

    log_redirect = ">>" if append_log else ">"
    log_start_command = (
        f"log_start=$(wc -l < {q(log_file)} 2>/dev/null || echo 0)"
        if append_log
        else "log_start=0"
    )
    start_cmd = f"""
cd ~
test -f pyproject.toml
{UV_LOOKUP_SCRIPT}
{log_start_command}
nohup "$uv_bin" run python -m {q(module)} {log_redirect} {q(log_file)} 2>&1 < /dev/null &
pid=$!
echo "$pid" > {q(pid_file)}

for _ in $(seq 1 {START_VERIFY_SECONDS}); do
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "Process exited during startup. New log lines:" >&2
        tail -n +"$((log_start + 1))" {q(log_file)} >&2 || true
        exit 1
    fi
done

echo "Started PID $pid; still running after {START_VERIFY_SECONDS} seconds."
"""

    status, out, err = run_as_flaskapp(
        ssh,
        start_cmd,
        abort_on_fail=True,
        return_output=True,
        timeout=30,
    )

    if status == 0:
        if out:
            print(out)
        print(f"{label} started in the background.")
        return True

    return False


def start_server(ssh):
    supervisor = get_running_processes(ssh, SUPERVISOR_PROCESS_PATTERN)
    if supervisor:
        print("CARIS supervisor already appears to be running:")
        print(supervisor)
        return _wait_for_supervised_children(ssh)

    supervisor_available = run_as_flaskapp(
        ssh,
        "cd ~ && test -f utils/process_supervisor.py",
        abort_on_fail=False,
        timeout=10,
    )
    if not supervisor_available:
        # A rollback may restore a release from before the supervisor existed.
        # Keep that release recoverable without weakening new-release startup.
        print(
            "This release predates the CARIS supervisor; starting the two "
            "legacy background processes."
        )
        flask_ok = _start_background_module(
            ssh,
            label="Flask app",
            module=APP_MODULE,
            pattern=PROCESS_PATTERN,
            log_file="server.log",
            pid_file="server.pid",
        )
        gateway_ok = _start_background_module(
            ssh,
            label="ACS media gateway",
            module=MEDIA_GATEWAY_MODULE,
            pattern=MEDIA_GATEWAY_PROCESS_PATTERN,
            log_file="media-gateway.log",
            pid_file="media-gateway.pid",
        )
        if flask_ok and gateway_ok:
            return True
        print("Legacy CARIS startup was incomplete; stopping partial services.")
        stop_server(ssh)
        return False

    legacy_processes = [
        output
        for output in (
            get_running_processes(ssh, PROCESS_PATTERN),
            get_running_processes(ssh, MEDIA_GATEWAY_PROCESS_PATTERN),
        )
        if output
    ]
    if legacy_processes:
        print(
            "Refusing to start the supervisor while unsupervised CARIS "
            "processes are running. Stop services first."
        )
        for output in legacy_processes:
            print(output)
        return False

    supervisor_started = _start_background_module(
        ssh,
        label="CARIS supervisor",
        module=SUPERVISOR_MODULE,
        pattern=SUPERVISOR_PROCESS_PATTERN,
        log_file="supervisor-bootstrap.log",
        pid_file="supervisor.pid",
        append_log=False,
    )
    if not supervisor_started:
        # The supervisor may have spawned one child before an unexpected
        # startup failure. Remove any partial runtime before deploy rollback
        # replaces files underneath it.
        stop_server(ssh)
        return False
    if _wait_for_supervised_children(ssh):
        return True

    # A supervisor intentionally remains alive while a crashing child backs
    # off and retries. Treat that as a failed release startup, and stop the
    # complete runtime before the deploy path restores the previous release.
    print("Supervised CARIS startup failed; stopping the incomplete runtime.")
    stop_server(ssh)
    return False


def _stop_process(ssh, *, label, pattern):
    print(f"Stopping {label}...")

    stop_cmd = f"""
if pgrep -u {q(APP_USER)} -f {q(pattern)} >/dev/null; then
    pkill -15 -u {q(APP_USER)} -f {q(pattern)} || true

    for _ in $(seq 1 {PROCESS_STOP_GRACE_SECONDS}); do
        if ! pgrep -u {q(APP_USER)} -f {q(pattern)} >/dev/null; then
            echo "Stopped."
            exit 0
        fi
        sleep 1
    done

    echo "Still running after SIGTERM; sending SIGKILL..." >&2
    pkill -9 -u {q(APP_USER)} -f {q(pattern)} || true
    sleep 1

    if pgrep -u {q(APP_USER)} -f {q(pattern)} >/dev/null; then
        echo "Could not stop all matching processes." >&2
        pgrep -u {q(APP_USER)} -af {q(pattern)} >&2 || true
        exit 1
    fi

    echo "Stopped with SIGKILL."
else
    echo "Process was not running."
fi
"""

    status, out, err = run_root(
        ssh,
        stop_cmd,
        abort_on_fail=True,
        return_output=True,
        timeout=STOP_TIMEOUT_SECONDS,
    )

    if out:
        print(out)
    if err and status == 0:
        print(err)

    return status == 0


def stop_server(ssh):
    supervisor_ok = _stop_process(
        ssh,
        label="CARIS supervisor",
        pattern=SUPERVISOR_PROCESS_PATTERN,
    )
    # Clean up processes started by older deployments, and provide a backstop
    # if the supervisor itself had to be killed before its children exited.
    gateway_ok = _stop_process(
        ssh,
        label="ACS media gateway",
        pattern=MEDIA_GATEWAY_PROCESS_PATTERN,
    )
    flask_ok = _stop_process(
        ssh,
        label="Flask app",
        pattern=PROCESS_PATTERN,
    )
    return supervisor_ok and gateway_ok and flask_ok


def restart_server(ssh):
    if stop_server(ssh):
        return start_server(ssh)
    return False


def request_vm_reboot(ssh):
    print("Rebooting VM...")

    reboot_cmd = """
sync
nohup sh -c 'sleep 1; systemctl reboot || reboot' >/dev/null 2>&1 &
"""
    command, input_data = _root_command_for_context(reboot_cmd)

    try:
        result = run_remote(
            ssh,
            command,
            timeout=REBOOT_REQUEST_TIMEOUT_SECONDS,
            input_data=input_data,
        )
    except (EOFError, OSError, socket.error, paramiko.SSHException) as exc:
        print(f"SSH disconnected while requesting reboot: {exc}")
        return True

    if result.ok:
        print("Reboot requested.")
        return True

    status = -1 if result.status is None else result.status
    if result.timed_out:
        print("Timed out while requesting reboot.")
    else:
        print(f"Reboot request failed with status {status}.")

    if result.stdout:
        print(f"Output:\n{result.stdout}")
    if result.stderr:
        print(f"Error output:\n{result.stderr}")

    return False


def wait_for_ssh_after_reboot(host, user, password, previous_boot_id):
    print(
        "Waiting for SSH to come back online "
        f"(up to {REBOOT_WAIT_TIMEOUT_SECONDS // 60} minutes)."
    )

    deadline = time.monotonic() + REBOOT_WAIT_TIMEOUT_SECONDS
    attempt = 1
    last_error = None

    time.sleep(REBOOT_RETRY_SECONDS)

    while time.monotonic() <= deadline:
        print(f"SSH probe {attempt}: trying to log in...")

        try:
            ssh = connect_ssh(host, user, password)
        except (OSError, socket.error, paramiko.SSHException) as exc:
            last_error = exc
            print(f"SSH is not ready yet: {exc}")
        else:
            boot_id = read_remote_boot_id(ssh)
            # The reboot command is scheduled asynchronously; checking boot_id
            # avoids racing ahead on the pre-reboot SSH daemon.
            if previous_boot_id is not None and boot_id == previous_boot_id:
                print("SSH is still on the old boot; waiting for reboot to complete.")
                ssh.close()
            else:
                print("SSH login succeeded after reboot.")
                return ssh

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break

        time.sleep(min(REBOOT_RETRY_SECONDS, remaining))
        attempt += 1

    print(
        "Timed out waiting for SSH after reboot. "
        "Manual recovery may be required before deploying."
    )
    if last_error is not None:
        print(f"Last SSH error: {last_error}")

    return None


def reboot_and_reconnect(ssh, host, user, password):
    previous_boot_id = read_remote_boot_id(ssh)

    if not request_vm_reboot(ssh):
        return None

    try:
        ssh.close()
    except Exception:
        pass

    return wait_for_ssh_after_reboot(host, user, password, previous_boot_id)


def view_logs(ssh):
    print(f"Fetching last {LOG_TAIL_LINES} lines of CARIS service logs...")

    cmd = f"""
cd ~
found=0
for log_file in supervisor.log supervisor-bootstrap.log server.log media-gateway.log; do
    if [ -f "$log_file" ]; then
        found=1
        echo "===== $log_file ====="
        tail -n {LOG_TAIL_LINES} "$log_file"
    else
        echo "$log_file does not exist." >&2
    fi
done
if [ "$found" -eq 0 ]; then
    exit 1
fi
"""

    status, out, err = run_as_flaskapp(
        ssh,
        cmd,
        abort_on_fail=False,
        return_output=True,
        timeout=15,
    )

    if out:
        print("\n--- BEGIN LOGS ---")
        print(out)
        print("--- END LOGS ---\n")
    else:
        print("Log file is empty or unavailable.")

    if err:
        print(f"Error output: {err}")


def live_tail_logs(ssh):
    print(
        "Live tailing supervisor, bootstrap, server, and media-gateway logs. "
        "Press Ctrl+C to stop and return to the menu.\n"
    )

    cmd = f"""
cd ~
if [ ! -f supervisor.log ] && [ ! -f supervisor-bootstrap.log ] && [ ! -f server.log ] && [ ! -f media-gateway.log ]; then
    echo "No CARIS service logs exist." >&2
    exit 1
fi

tail -n {LIVE_LOG_INITIAL_LINES} -F supervisor.log supervisor-bootstrap.log server.log media-gateway.log
"""

    command, input_data = _flaskapp_command_for_context(cmd)
    status = run_streaming_remote(ssh, command, input_data=input_data)

    if status not in (0, None):
        print(f"\nLive log tail exited with status {status}.")


def system_stats(ssh):
    print("Fetching system statistics...")

    commands = [
        ("Uptime & Load", "uptime"),
        ("Memory Usage", "free -h"),
        ("Disk Usage", "df -h /"),
    ]

    for title, cmd in commands:
        print(f"\n[{title}]")

        status, out, err = run_root(
            ssh,
            cmd,
            abort_on_fail=False,
            return_output=True,
            timeout=15,
        )

        if out:
            print(out)
        if err:
            print(f"Error output: {err}")

    print()


def clean_directory(ssh):
    print("Cleaning flaskapp home directory (keeping .env, .local, and .venv)...")

    clean_cmd = """
cd ~
home=$(pwd -P)

if [ -z "$home" ] || [ "$home" = "/" ]; then
    echo "Refusing to clean unsafe home directory: '$home'" >&2
    exit 1
fi

find "$home" -mindepth 1 -maxdepth 1 \
    ! -name ".env" \
    ! -name ".local" \
    ! -name ".venv" \
    -exec rm -rf -- {} +
"""

    success = run_as_flaskapp(ssh, clean_cmd, timeout=LONG_COMMAND_TIMEOUT_SECONDS)

    if success:
        print("Directory cleaned.")

    return success


def stage_deploy_zip(ssh, zip_path):
    remote_zip = f"/tmp/flaskapp_upload_{uuid.uuid4().hex}.zip"
    stage_name = f".deploy_stage_{uuid.uuid4().hex}"
    print(f"Uploading {zip_path} to {remote_zip}...")

    sftp = None
    try:
        sftp = ssh.open_sftp()
        sftp.put(zip_path, remote_zip)
        sftp.chmod(remote_zip, 0o600)
    except Exception as exc:
        print(f"Upload failed: {exc}")
        return None
    finally:
        if sftp is not None:
            try:
                sftp.close()
            except Exception:
                pass

    ownership_cmd = f"""
chown -- {q(APP_USER)} {q(remote_zip)}
chmod 600 -- {q(remote_zip)}
"""
    if not run_root(ssh, ownership_cmd, timeout=15):
        run_root(ssh, f"rm -f -- {q(remote_zip)}", abort_on_fail=False, timeout=15)
        return None

    print("Extracting zip into a remote staging directory...")

    extract_cmd = f"""
cd ~
remote_zip={q(remote_zip)}
stage_name={q(stage_name)}
trap 'rm -f "$remote_zip"' EXIT

python3 - "$remote_zip" "$stage_name" <<'PY'
import os
import shutil
import stat
import sys
import zipfile
from pathlib import Path

zip_path = Path(sys.argv[1])
stage_name = sys.argv[2]
home = Path.home().resolve()
work = home / (".deploy_extract_" + str(os.getpid()))
stage = (home / stage_name).resolve()
protected_names = {{".env", ".local", ".venv"}}
skip_names = {{"__MACOSX", ".DS_Store"}}
reserved_prefixes = (".deploy_stage_", ".deploy_backup_")

if not stage_name.startswith(".deploy_stage_") or "/" in stage_name or chr(92) in stage_name:
    raise RuntimeError(f"unsafe stage directory name: {{stage_name!r}}")

if home not in stage.parents:
    raise RuntimeError(f"stage directory escapes home: {{stage}}")

if work.exists():
    shutil.rmtree(work)

if stage.exists():
    shutil.rmtree(stage)

work.mkdir(mode=0o700)
stage.mkdir(mode=0o700)

try:
    with zipfile.ZipFile(zip_path) as zf:
        entries = []

        for info in zf.infolist():
            name = info.filename

            if not name:
                continue

            if chr(92) in name or name.startswith("/"):
                raise RuntimeError(f"unsafe zip path: {{name!r}}")

            normalized = name.rstrip("/")

            if not normalized:
                continue

            parts = tuple(normalized.split("/"))

            if any(part in ("", ".", "..") for part in parts):
                raise RuntimeError(f"unsafe zip path: {{name!r}}")

            mode = info.external_attr >> 16

            if stat.S_IFMT(mode) == stat.S_IFLNK:
                raise RuntimeError(f"refusing to extract symlink from zip: {{name!r}}")

            if any(part in skip_names for part in parts):
                continue

            target = work.joinpath(*parts).resolve()

            if target != work and work not in target.parents:
                raise RuntimeError(f"zip path escapes extraction dir: {{name!r}}")

            entries.append((info, parts))

        if not entries:
            raise RuntimeError("zip file is empty")

        zf.extractall(work)

    top_names = {{parts[0] for _, parts in entries}}
    payload_prefix = None

    if len(top_names) == 1:
        only_top = next(iter(top_names))
        has_top_level_file = any(len(parts) == 1 and not info.is_dir() for info, parts in entries)
        if not has_top_level_file:
            payload_prefix = only_top

    payload = work / payload_prefix if payload_prefix else work

    moved = []

    for item in sorted(payload.iterdir(), key=lambda p: p.name):
        if item.name in skip_names:
            continue

        if item.name in protected_names:
            print(f"Skipping protected top-level item: {{item.name}}")
            continue

        if any(item.name.startswith(prefix) for prefix in reserved_prefixes):
            raise RuntimeError(f"refusing reserved top-level deploy path: {{item.name!r}}")

        dest = stage / item.name
        shutil.move(str(item), str(dest))
        moved.append(item.name)

    if not moved:
        raise RuntimeError("zip did not contain any deployable top-level items")

    preview = ", ".join(moved[:20])
    suffix = " ..." if len(moved) > 20 else ""
    print(f"Staged {{len(moved)}} top-level item(s): {{preview}}{{suffix}}")

except Exception:
    shutil.rmtree(stage, ignore_errors=True)
    raise
finally:
    shutil.rmtree(work, ignore_errors=True)
PY
"""

    status, out, err = run_as_flaskapp(
        ssh,
        extract_cmd,
        abort_on_fail=True,
        return_output=True,
        timeout=LONG_COMMAND_TIMEOUT_SECONDS,
    )

    if status == 0:
        if out:
            print(out)
        print(f"Upload staged as {stage_name}.")
        return stage_name

    return None


def promote_staged_release(ssh, stage_name):
    backup_name = f".deploy_backup_{uuid.uuid4().hex}"
    print(f"Promoting staged release {stage_name}...")

    promote_cmd = f"""
cd ~
stage_name={q(stage_name)}
backup_name={q(backup_name)}

python3 - "$stage_name" "$backup_name" <<'PY'
import shutil
import sys
from pathlib import Path

stage_name = sys.argv[1]
backup_name = sys.argv[2]
home = Path.home().resolve()
protected_names = {{".env", ".local", ".venv"}}
reserved_prefixes = (".deploy_stage_", ".deploy_backup_")

def checked_child(name, prefix):
    if not name.startswith(prefix) or "/" in name or chr(92) in name:
        raise RuntimeError(f"unsafe deploy directory name: {{name!r}}")

    path = (home / name).resolve()

    if home not in path.parents:
        raise RuntimeError(f"deploy directory escapes home: {{path}}")

    return path

stage = checked_child(stage_name, ".deploy_stage_")
backup = checked_child(backup_name, ".deploy_backup_")

if not stage.is_dir():
    raise RuntimeError(f"stage directory does not exist: {{stage_name}}")

if backup.exists():
    shutil.rmtree(backup)

backup.mkdir(mode=0o700)

def remove_path(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()

def restore_backup():
    for item in list(home.iterdir()):
        if item.name in protected_names or item.name == backup_name:
            continue
        remove_path(item)

    for item in sorted(backup.iterdir(), key=lambda p: p.name):
        shutil.move(str(item), str(home / item.name))

try:
    backed_up = 0

    for item in sorted(home.iterdir(), key=lambda p: p.name):
        if item.name in protected_names or item.name in {{stage_name, backup_name}}:
            continue

        if any(item.name.startswith(prefix) for prefix in reserved_prefixes):
            remove_path(item)
            continue

        shutil.move(str(item), str(backup / item.name))
        backed_up += 1

    promoted = 0

    for item in sorted(stage.iterdir(), key=lambda p: p.name):
        dest = home / item.name
        if dest.exists() or dest.is_symlink():
            raise RuntimeError(f"promotion destination unexpectedly exists: {{dest.name}}")

        shutil.move(str(item), str(dest))
        promoted += 1

    stage.rmdir()

    if promoted == 0:
        raise RuntimeError("staged release was empty")

except Exception:
    restore_backup()
    raise

print(f"Promoted {{promoted}} item(s); previous release backed up as {{backup.name}}")
PY
"""

    status, out, err = run_as_flaskapp(
        ssh,
        promote_cmd,
        abort_on_fail=True,
        return_output=True,
        timeout=LONG_COMMAND_TIMEOUT_SECONDS,
    )

    if status == 0:
        if out:
            print(out)
        return backup_name

    return None


def remove_remote_deploy_dir(ssh, name):
    cleanup_cmd = f"""
cd ~
name={q(name)}

python3 - "$name" <<'PY'
import shutil
import sys
from pathlib import Path

name = sys.argv[1]
home = Path.home().resolve()

if not (
    name.startswith(".deploy_stage_")
    or name.startswith(".deploy_backup_")
) or "/" in name or chr(92) in name:
    raise RuntimeError(f"unsafe deploy directory name: {{name!r}}")

path = (home / name).resolve()

if home not in path.parents:
    raise RuntimeError(f"deploy directory escapes home: {{path}}")

shutil.rmtree(path, ignore_errors=True)
PY
"""

    return run_as_flaskapp(ssh, cleanup_cmd, abort_on_fail=False, timeout=60)


def rollback_release(ssh, backup_name):
    print(f"Rolling back to {backup_name}...")

    rollback_cmd = f"""
cd ~
backup_name={q(backup_name)}

python3 - "$backup_name" <<'PY'
import shutil
import sys
from pathlib import Path

backup_name = sys.argv[1]
home = Path.home().resolve()
protected_names = {{".env", ".local", ".venv"}}

if not backup_name.startswith(".deploy_backup_") or "/" in backup_name or chr(92) in backup_name:
    raise RuntimeError(f"unsafe backup directory name: {{backup_name!r}}")

backup = (home / backup_name).resolve()

if home not in backup.parents:
    raise RuntimeError(f"backup directory escapes home: {{backup}}")

if not backup.is_dir():
    raise RuntimeError(f"backup directory does not exist: {{backup_name}}")

def remove_path(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()

for item in sorted(home.iterdir(), key=lambda p: p.name):
    if item.name in protected_names or item.name == backup_name:
        continue
    remove_path(item)

restored = 0
for item in sorted(backup.iterdir(), key=lambda p: p.name):
    shutil.move(str(item), str(home / item.name))
    restored += 1

backup.rmdir()
print(f"Restored {{restored}} item(s) from {{backup_name}}")
PY
"""

    status, out, err = run_as_flaskapp(
        ssh,
        rollback_cmd,
        abort_on_fail=True,
        return_output=True,
        timeout=LONG_COMMAND_TIMEOUT_SECONDS,
    )

    if out:
        print(out)

    return status == 0


def upload_and_extract(ssh):
    zip_path = prompt_deploy_zip_path()
    if zip_path is None:
        return False

    stage_name = stage_deploy_zip(ssh, zip_path)
    if stage_name is None:
        return False

    backup_name = promote_staged_release(ssh, stage_name)
    if backup_name is None:
        remove_remote_deploy_dir(ssh, stage_name)
        return False

    print(f"Upload and promotion complete. Previous release backup: {backup_name}")
    return True


def ensure_uv(ssh):
    print("Ensuring uv is installed...")

    cmd = f"""
cd ~

uv_bin=$(command -v uv || true)
if [ -z "$uv_bin" ] && [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
fi

if [ -n "$uv_bin" ]; then
    "$uv_bin" --version
    exit 0
fi

mkdir -p "$HOME/.local/bin"

if command -v curl >/dev/null; then
    curl -LsSf {q(UV_INSTALL_URL)} | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
elif command -v wget >/dev/null; then
    wget -qO- {q(UV_INSTALL_URL)} | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
else
    echo "Neither curl nor wget is available to install uv." >&2
    exit 1
fi

"$HOME/.local/bin/uv" --version
"""

    success = run_as_flaskapp(ssh, cmd, timeout=LONG_COMMAND_TIMEOUT_SECONDS)

    if success:
        print("uv is ready.")

    return success


def sync_nginx_config(ssh):
    """Install CARIS' nginx request-size include atomically and reload nginx."""
    print("Synchronizing CARIS nginx configuration...")
    cmd = f"""
command -v nginx >/dev/null
target={q(NGINX_LIMITS_PATH)}
target_dir=$(dirname "$target")
test -d "$target_dir"

# Refuse to layer a change on top of an already-invalid nginx configuration.
nginx -t

tmp=$(mktemp "$target_dir/.caris_limits.XXXXXX")
backup=$(mktemp "$target_dir/.caris_limits_backup.XXXXXX")
had_target=0
preserve_backup=0
cleanup() {{
    rm -f -- "$tmp"
    if [ "$preserve_backup" -eq 0 ]; then
        rm -f -- "$backup"
    fi
}}
trap cleanup EXIT

restore_prior() {{
    if [ "$had_target" -eq 1 ]; then
        if ! mv -f -- "$backup" "$target"; then
            preserve_backup=1
            echo "Automatic rollback failed; prior config retained at $backup" >&2
            return 1
        fi
    elif ! rm -f -- "$target"; then
        echo "Automatic rollback failed while removing new config: $target" >&2
        return 1
    fi
}}

printf '%s' {q(NGINX_LIMITS_CONTENT)} > "$tmp"
chown root:root "$tmp"
chmod 0644 "$tmp"

if [ -L "$target" ]; then
    echo "Refusing to replace symlinked nginx path: $target" >&2
    exit 1
fi
if [ -e "$target" ] && [ ! -f "$target" ]; then
    echo "Refusing to replace non-regular nginx path: $target" >&2
    exit 1
fi
if [ -f "$target" ] && cmp -s -- "$tmp" "$target"; then
    rm -f -- "$tmp" "$backup"
    nginx -s reload
    echo "nginx configuration already current; validated and reloaded."
    exit 0
fi
if [ -f "$target" ]; then
    cp -p -- "$target" "$backup"
    had_target=1
fi

mv -f -- "$tmp" "$target"
if ! nginx -t; then
    if ! restore_prior; then
        exit 1
    fi
    nginx -t || true
    echo "New nginx configuration failed validation and was rolled back." >&2
    exit 1
fi

if ! nginx -s reload; then
    if ! restore_prior; then
        exit 1
    fi
    if nginx -t; then
        nginx -s reload || true
    fi
    echo "nginx reload failed; the prior configuration was restored." >&2
    exit 1
fi

rm -f -- "$backup"
echo "nginx configuration synchronized and reloaded."
"""

    success = run_root(ssh, cmd, timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS)
    if success:
        print("CARIS nginx configuration is current.")
    return success


def full_deploy(ssh, host, user, password):
    if not stop_server(ssh):
        return False, ssh

    ssh = reboot_and_reconnect(ssh, host, user, password)
    if ssh is None:
        return False, None

    if not preflight(ssh):
        return False, ssh

    zip_path = prompt_deploy_zip_path()
    if zip_path is None:
        print("No valid deploy zip selected; attempting to restart the existing release.")
        start_server(ssh)
        return False, ssh

    stage_name = stage_deploy_zip(ssh, zip_path)
    if stage_name is None:
        print("Upload/staging failed; attempting to restart the existing release.")
        start_server(ssh)
        return False, ssh

    backup_name = promote_staged_release(ssh, stage_name)
    if backup_name is None:
        remove_remote_deploy_dir(ssh, stage_name)
        print("Promotion failed; attempting to restart the existing release.")
        start_server(ssh)
        return False, ssh

    deploy_ok = False

    if ensure_uv(ssh) and sync_nginx_config(ssh):
        deploy_ok = start_server(ssh)

    if deploy_ok:
        print(f"Full deploy complete. Previous release backup: {backup_name}")
        return True, ssh

    print("Full deploy failed after promotion; attempting rollback.")

    if rollback_release(ssh, backup_name):
        print("Rollback completed. Attempting to start the previous release.")
        start_server(ssh)
    else:
        print("Rollback failed. Manual recovery is required.")

    return False, ssh


def connect_ssh(host, user, password):
    known_hosts_path = os.path.expanduser("~/.ssh/known_hosts")

    ssh = paramiko.SSHClient()
    ssh.load_system_host_keys()

    try:
        ssh.load_host_keys(known_hosts_path)
    except FileNotFoundError:
        pass

    ssh.set_missing_host_key_policy(ConfirmAddPolicy(known_hosts_path))

    using_password = bool(password)

    ssh.connect(
        host,
        username=user,
        password=password or None,
        timeout=CONNECT_TIMEOUT_SECONDS,
        auth_timeout=AUTH_TIMEOUT_SECONDS,
        banner_timeout=BANNER_TIMEOUT_SECONDS,
        look_for_keys=not using_password,
        allow_agent=not using_password,
    )

    transport = ssh.get_transport()
    if transport is not None:
        transport.set_keepalive(30)

    return ssh


def main():
    host = input("Enter server IP/hostname: ").strip()
    user = input("Enter SSH username (root or sudo-capable user): ").strip() or "root"
    password = getpass.getpass("Enter SSH password (leave blank to use SSH agent/key): ")

    print("Connecting to server...")
    ssh = None

    try:
        ssh = connect_ssh(host, user, password)
        print("SSH connection established.\n")

        if not configure_remote_context(ssh, user, password):
            return

        if not preflight(ssh):
            return

        while True:
            clear_terminal()
            print("\n--- Management Menu ---")
            print("1. Check App Status")
            print("2. Start Services")
            print("3. Stop Services")
            print("4. Restart Services")
            print(f"5. View Logs (last {LOG_TAIL_LINES} lines)")
            print("6. System Stats (RAM/CPU/Disk)")
            print("7. Ensure uv Installed")
            print("8. Clean Directory")
            print("9. Upload, Validate & Promote Zip")
            print("10. Full Deploy (Stop, Reboot, Upload, Promote, Start)")
            print("11. Sync nginx Config")
            print("12. Live Tail Logs")
            print("13. Exit")

            choice = input("Select an option (1-13): ").strip()

            if choice == "1":
                check_status(ssh)
                pause_for_menu()
            elif choice == "2":
                start_server(ssh)
                pause_for_menu()
            elif choice == "3":
                stop_server(ssh)
                pause_for_menu()
            elif choice == "4":
                restart_server(ssh)
                pause_for_menu()
            elif choice == "5":
                view_logs(ssh)
                pause_for_menu()
            elif choice == "6":
                system_stats(ssh)
                pause_for_menu()
            elif choice == "7":
                ensure_uv(ssh)
                pause_for_menu()
            elif choice == "8":
                clean_directory(ssh)
                pause_for_menu()
            elif choice == "9":
                upload_and_extract(ssh)
                pause_for_menu()
            elif choice == "10":
                _, ssh = full_deploy(ssh, host, user, password)
                if ssh is None:
                    print("SSH connection is unavailable; exiting management menu.")
                    pause_for_menu()
                    break
                pause_for_menu()
            elif choice == "11":
                sync_nginx_config(ssh)
                pause_for_menu()
            elif choice == "12":
                live_tail_logs(ssh)
                pause_for_menu()
            elif choice == "13":
                print("Exiting...")
                break
            else:
                print("Invalid selection.")
                pause_for_menu()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except (paramiko.SSHException, socket.error, OSError) as exc:
        print(f"Connection or execution failed: {exc}")
    finally:
        if ssh is not None:
            ssh.close()


if __name__ == "__main__":
    main()
