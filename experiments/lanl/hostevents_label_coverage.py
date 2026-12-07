"""Подсчёт покрытия двух наблюдаемых функций хостов в LANL HostEvents."""

import argparse
import bz2
import csv
import json
import re
from pathlib import Path


EVENT_FIELD = re.compile(rb'"EventID"\s*:\s*"?(4769|4800|4801)(?=[",}\s])')


def load_hosts(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {row["host_id"].strip().casefold() for row in csv.DictReader(stream)}


def audit(archive, cohorts):
    kerberos_events = 0
    kerberos_success_events = 0
    kerberos_before_status, kerberos, interactive = set(), set(), set()
    with bz2.open(archive, "rb") as stream:
        for line in stream:
            if EVENT_FIELD.search(line) is None:
                continue
            row = json.loads(line)
            event = int(row["EventID"])
            if event not in (4769, 4800, 4801):
                continue
            # Для 4769 это регистратор события на контроллере домена.
            host = row.get("LogHost") or row.get("Computer")
            if not isinstance(host, str) or not host.strip():
                raise ValueError(f"В событии {event} отсутствует LogHost/Computer")
            host = host.strip().casefold()
            if event == 4769:
                kerberos_events += 1
                kerberos_before_status.add(host)
                if str(row.get("Status", "")).lower() in {"0x0", "0"}:
                    kerberos_success_events += 1
                    kerberos.add(host)
            else:
                interactive.add(host)

    def counts(hosts):
        return {
            "hosts": len(hosts),
            "kerberos_log_hosts_before_status": len(hosts & kerberos_before_status),
            "kerberos_log_hosts_after_status": len(hosts & kerberos),
            "interactive_hosts": len(hosts & interactive),
            "both": len(hosts & kerberos & interactive),
            "kerberos_only": len(hosts & (kerberos - interactive)),
            "interactive_only": len(hosts & (interactive - kerberos)),
        }

    return {
        "event_4769_before_status": kerberos_events,
        "event_4769_after_status": kerberos_success_events,
        "all_candidate_hosts": counts(kerberos_before_status | interactive),
        "cohorts": {name: counts(hosts) for name, hosts in cohorts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--eval-hosts", required=True, type=Path)
    args = parser.parse_args()
    cohorts = {"netflow_train": load_hosts(args.cohort),
               "netflow_eval": load_hosts(args.eval_hosts)}
    print(json.dumps(audit(args.archive, cohorts), indent=2))


if __name__ == "__main__":
    main()
