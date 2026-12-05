import json

import pandas as pd

from evaluation import clusters


def test_cluster_report_matches_observed_services_and_later_window(tmp_path, monkeypatch, capsys):
    earlier = tmp_path / "earlier.csv"
    later = tmp_path / "later.csv"
    flows = tmp_path / "flows.csv"
    earlier.write_text("host_id,emb_0,emb_1\n001,1,0\n002,1e200,0\n003,0,1\n004,0,3\n")
    later.write_text("host_id,emb_0,emb_1\n004,100,0\n002,0,1e-200\n003,1,0\n001,0,1\n")
    flows.write_text(
        "src,dst,proto,dst_port\nclient,001,tcp,443\nclient,001,TCP,443\nclient,002,TCP,443\n"
        "client,003,udp,53\nclient,004,UDP,53\nclient,005,TCP,80\nclient,006,,80\n"
    )
    monkeypatch.setattr("sys.argv", [
        "clusters", "--embeddings", str(earlier), "--reference-flows", str(flows),
        "--later-embeddings", str(later), "--groups", "2",
    ])
    clusters.main()
    report = json.loads(capsys.readouterr().out)
    assert report["group_sizes"] == [2, 2]
    assert report["observed_service_agreement"] == {
        "adjusted_rand": 1.0, "shared_hosts": 4, "first_hosts": 4, "second_hosts": 5,
        "first_groups_on_shared_hosts": 2, "second_groups_on_shared_hosts": 2,
    }
    assert report["temporal_agreement"]["adjusted_rand"] == 1.0


def test_cluster_comparison_flags_degenerate_evidence():
    hosts = ["a", "b", "c", "d"]
    collapsed = pd.Series([0, 0, 0, 0], index=hosts)
    one_per_host = pd.Series([0, 1, 2, 3], index=hosts)
    real_partition = pd.Series([0, 0, 1, 1], index=hosts)
    for degenerate in (collapsed, one_per_host):
        assert clusters.compare(real_partition, degenerate)["adjusted_rand"] is None
    no_common = clusters.compare(real_partition, pd.Series([0], index=["unknown"]))
    assert no_common["shared_hosts"] == 0
    assert no_common["adjusted_rand"] is None
