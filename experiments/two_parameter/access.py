"""OpenSSH transport for the Windows study pair, configured on the coordinator."""

import os
import re
from pathlib import Path


def settings():
    directory = os.environ["PD_B_DIRECTORY"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", directory):
        raise ValueError("Use a single remote directory name under the SSH user's home")
    flags = ["-i", str(Path(os.environ["PD_B_KEY"]).expanduser()), "-o", "BatchMode=yes",
             "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "UpdateHostKeys=no", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15",
             "-o", "ServerAliveCountMax=3", "-o", "BindAddress=" + os.environ["PD_A_BIND"]]
    return os.environ["PD_B_SSH"], directory, flags


def ssh(command):
    host, directory, flags = settings()
    return ["ssh", "-T", *flags, host, f"cd {directory} && {command}"]


def copy_from(path, destination):
    host, directory, flags = settings()
    return ["scp", "-q", *flags, f"{host}:{directory}/{path}", str(destination)]
