#!/usr/bin/env bash
# Install and start a single-node Slurm (slurmctld + slurmd + slurmdbd, with a
# MariaDB accounting database, and munge) on this machine, for the end-to-end
# test. Expects a Debian/Ubuntu machine without systemd -- a plain
# `ubuntu:24.04` container -- and root, or sudo.
#
# Accounting is real, not disabled: with `accounting_storage/none`, Slurm 23.11
# leaves every job pending as `InvalidAccount`. It also gives asimov's
# `sacct`-based job history something to query, as on a production cluster.
#
# Usage: setup-slurm.sh [user ...]   (users allowed to submit; default: root)
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

# Run a command as another user, whether or not we are root.
as_user() {
  local user="$1"; shift
  if [ -z "$SUDO" ]; then runuser -u "$user" -- "$@"; else sudo -u "$user" "$@"; fi
}

USERS=("$@")
if [ "${#USERS[@]}" -eq 0 ]; then USERS=(root); fi

if ! command -v sbatch >/dev/null 2>&1 || ! command -v slurmdbd >/dev/null 2>&1 \
   || ! command -v mariadbd >/dev/null 2>&1; then
  $SUDO apt-get update -q
  $SUDO apt-get install -y -q slurm-wlm slurmdbd munge mariadb-server
fi

HOST="$(hostname -s)"
# Leave headroom for the rest of the machine.
MEMORY="$(awk '/MemTotal/ {printf "%d", $2/1024*0.8}' /proc/meminfo)"
# The node's real hardware, as slurmd sees it: a wrong socket/core/thread
# layout makes slurmd complain and can leave the node invalid.
NODE_LINE="$(slurmd -C | head -n1 | sed -E "s/RealMemory=[0-9]+/RealMemory=${MEMORY}/")"
DB_PASSWORD="slurm-ci-only"

# Start a daemon, and fail with its log if it does not start or stay up.
# Slurm's daemons report most start-up failures only in their own log, and
# may exit non-zero before they fork -- so `set -e` must not get there first.
start_daemon() {
  local name="$1"
  if $SUDO "/usr/sbin/${name}" && sleep 2 && pgrep -x "${name}" >/dev/null; then
    return 0
  fi
  echo "${name} did not start. Its log:" >&2
  $SUDO tail -n 40 "/var/log/slurm/${name}.log" >&2 || true
  echo "--- cgroups ---" >&2
  stat -fc 'filesystem type of /sys/fs/cgroup: %T' /sys/fs/cgroup >&2 || true
  cat /proc/self/cgroup >&2 || true
  ls -la /sys/fs/cgroup >&2 || true
  cat /sys/fs/cgroup/cgroup.controllers /sys/fs/cgroup/cgroup.subtree_control >&2 || true
  exit 1
}

# --- munge: authentication between the Slurm daemons -----------------------
$SUDO install -d -o munge -g munge -m 0755 /run/munge /var/log/munge
$SUDO install -d -o munge -g munge -m 0700 /var/lib/munge /etc/munge
if [ ! -s /etc/munge/munge.key ]; then
  $SUDO /usr/sbin/mungekey --create
fi
$SUDO chown munge:munge /etc/munge/munge.key
$SUDO chmod 0400 /etc/munge/munge.key
if ! pgrep -x munged >/dev/null; then
  as_user munge /usr/sbin/munged --force
fi
munge -n | unmunge >/dev/null   # fail here, not later, if munge is broken

# --- the accounting database ------------------------------------------------
$SUDO service mariadb start
for _ in $(seq 1 30); do
  if $SUDO mariadb -e "SELECT 1" >/dev/null 2>&1; then break; fi
  sleep 1
done
$SUDO mariadb <<SQL
CREATE DATABASE IF NOT EXISTS slurm_acct_db;
CREATE USER IF NOT EXISTS 'slurm'@'localhost' IDENTIFIED BY '${DB_PASSWORD}';
GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost';
FLUSH PRIVILEGES;
SQL

# --- slurm ------------------------------------------------------------------
$SUDO install -d -o slurm -g slurm -m 0755 /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/slurm

$SUDO tee /etc/slurm/slurmdbd.conf >/dev/null <<CONF
AuthType=auth/munge
DbdHost=localhost
SlurmUser=slurm
DebugLevel=info
LogFile=/var/log/slurm/slurmdbd.log
PidFile=/run/slurm/slurmdbd.pid
StorageType=accounting_storage/mysql
StorageHost=localhost
StorageUser=slurm
StoragePass=${DB_PASSWORD}
StorageLoc=slurm_acct_db
CONF
# slurmdbd refuses to start if this file is readable by anyone else.
$SUDO chown slurm:slurm /etc/slurm/slurmdbd.conf
$SUDO chmod 0600 /etc/slurm/slurmdbd.conf

$SUDO tee /etc/slurm/slurm.conf >/dev/null <<CONF
ClusterName=ci
SlurmctldHost=${HOST}
SlurmUser=slurm
AuthType=auth/munge
MpiDefault=none
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SwitchType=switch/none
ReturnToService=2
SlurmctldPidFile=/run/slurm/slurmctld.pid
SlurmdPidFile=/run/slurm/slurmd.pid
SlurmdSpoolDir=/var/spool/slurmd
StateSaveLocation=/var/spool/slurmctld
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
SchedulerType=sched/backfill
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=localhost
JobAcctGatherType=jobacct_gather/linux
${NODE_LINE} State=UNKNOWN
PartitionName=main Nodes=${HOST} Default=YES MaxTime=INFINITE State=UP
CONF

# On a cgroup v2 host (GitHub's runners) slurmd tries to put slurmstepd into a
# systemd scope over D-Bus, and otherwise exits -- which is what happens where
# there is no systemd, as in a container. Have it manage its cgroup directly
# instead, which needs a writable /sys/fs/cgroup (a privileged container).
# Processes are still tracked by `linuxproc`, and nothing is enforced.
$SUDO tee /etc/slurm/cgroup.conf >/dev/null <<CONF
CgroupPlugin=autodetect
IgnoreSystemdOnFailure=yes
CONF

# With IgnoreSystemdOnFailure, slurmd makes its own scope under system.slice,
# but does not create system.slice itself, and in a container's cgroup
# namespace it is not there.
if [ "$(stat -fc %T /sys/fs/cgroup)" = "cgroup2fs" ]; then
  $SUDO mkdir -p /sys/fs/cgroup/system.slice
fi

# The daemons drop privileges to the slurm user themselves.
start_daemon slurmdbd
for _ in $(seq 1 30); do
  if $SUDO sacctmgr -n show cluster >/dev/null 2>&1; then break; fi
  sleep 1
done
start_daemon slurmctld
start_daemon slurmd

# --- accounts: jobs are refused unless the user has one ----------------------
for _ in $(seq 1 30); do
  if $SUDO sacctmgr -n show cluster | grep -q ci; then break; fi
  sleep 1
done
$SUDO sacctmgr -i add account ci Description="CI" Organization="CI" || true
for user in "${USERS[@]}"; do
  $SUDO sacctmgr -i add user "$user" Account=ci || true
done

# Wait for the node to come up.
state=""
for _ in $(seq 1 60); do
  state="$(sinfo -h -o '%T' 2>/dev/null | head -n1 || true)"
  if [ "$state" = "idle" ]; then
    sinfo
    echo "Slurm is ready."
    exit 0
  fi
  if [ "$state" = "down" ] || [ "$state" = "drained" ] || [ "$state" = "unk*" ]; then
    $SUDO scontrol update nodename="${HOST}" state=resume 2>/dev/null || true
  fi
  sleep 1
done
echo "Slurm did not come up. Node state: '${state:-none}'" >&2
$SUDO tail -n 30 /var/log/slurm/slurmdbd.log /var/log/slurm/slurmctld.log /var/log/slurm/slurmd.log >&2 || true
exit 1
