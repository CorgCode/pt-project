import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")

from deploy.inference.pair_explanation import PairGame, channels, explain_pair, traffic_summary


class TrafficEncoder:
    metadata = {"method": "toy_traffic_encoder", "model_version": "test", "dimensions": 4}

    def __init__(self):
        self.observations = []

    def infer(self, prepared):
        flows, hosts, start, end = prepared
        self.observations.append((flows.copy(), list(hosts), start, end))
        items = []
        for host in hosts:
            rows = traffic_summary(flows, host)
            vector = [1., rows[0]["flows"], rows[5]["flows"], sum(row["sent_bytes"] for row in rows) / 100.]
            items.append({"id": host, "v": vector, "norm": float(np.linalg.norm(vector))})
        return items


@pytest.fixture
def prepared():
    import io
    csv = "src,dst,proto,dst_port,bytes,resp_bytes,packets,resp_packets,ts,duration\na,b,6,443,200,40,4,2,1,1\na,d,17,53,30,20,1,1,2,1\nd,a,17,53,40,10,1,1,3,1\nb,d,6,443,100,20,2,1,4,1\nc,d,6,80,10,5,1,1,5,1\nd,c,17,53,30,10,1,1,6,1\n"
    return pd.read_csv(io.StringIO(csv)), ["a", "b", "c", "d"], 0, 10


def test_group_shap_explains_encoder_cosine_and_nearest_margin(prepared):
    encoder = TrafficEncoder()
    untouched = prepared[0].copy()
    result = explain_pair(encoder, prepared, "a", "b", reference="c")
    pd.testing.assert_frame_equal(prepared[0], untouched)
    actual = encoder.infer(prepared)
    unit = {row["id"]: np.asarray(row["v"]) / row["norm"] for row in actual}
    expected = float(unit["a"] @ unit["b"])
    assert result["outputs"]["pair_cosine"]["value"] == pytest.approx(expected)
    runner = result["runner"]
    assert result["traffic"]["runner"] == traffic_summary(untouched, runner)
    assert result["traffic_origin"]["status"] == "MANUAL"
    assert result["outputs"]["nearest_margin"]["value"] == pytest.approx(expected - unit["a"] @ unit[runner])
    for output in result["outputs"].values():
        assert output["base_value"] + sum(row["value"] for row in output["contributions"]) == pytest.approx(output["value"], abs=1e-10)
        assert abs(output["contributions"][2]["value"]) < 1e-10  # absent ICMP is a dummy player
    assert any(abs(row["value"]) > .001 for row in result["outputs"]["pair_cosine"]["contributions"])
    assert all(hosts == prepared[1] and start == 0 and end == 10 for _, hosts, start, end in encoder.observations)
    assert 1 < result["model_calls"] <= 256


def test_masking_keeps_other_traffic_and_source_population_fixed(prepared):
    game = PairGame(TrafficEncoder(), prepared, "a", "b", reference="c")
    game.predict(np.zeros((1, 8)))
    observed, hosts, start, end = game.adapter.observations[-1]
    context = prepared[0].loc[channels(prepared[0], "a") < 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(observed.iloc[:len(context)].reset_index(drop=True), context)
    assert hosts == prepared[1]
    assert "c" in set(observed.src) | set(observed.dst)  # reference traffic is cloned, not removed
    with pytest.raises(ValueError):
        game.predict(np.array([[.5] * 8]))


def test_committed_example_is_real_leader_and_locally_additive():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "noomo-ui/model/assets/leader-day90-pair.json"
    result = json.loads(path.read_text())
    assert result["model"]["method"] == "multiday_codebook"
    assert result["model"]["dimensions"] == 896
    assert result["model"]["checkpoint_sha256"] == "a1c4bfa15ed0c227aefd981f59b87769aece146efb232da90617e4f561b10211"
    vectors = {row["id"]: np.asarray(row["v"]) / row["norm"] for row in result["embeddings"]}
    score = float(vectors[result["a"]] @ vectors[result["b"]])
    assert result["outputs"]["pair_cosine"]["value"] == pytest.approx(score, abs=1e-10)
    assert result["rank"] == 1
    assert result["outputs"]["nearest_margin"]["value"] > 0
    for output in result["outputs"].values():
        assert output["base_value"] + sum(row["value"] for row in output["contributions"]) == pytest.approx(output["value"], abs=1e-10)


def test_background_sample_averages_reference_games_and_distance(prepared):
    encoder = TrafficEncoder()
    updates = []
    result = explain_pair(encoder, prepared, "a", "b", progress=lambda done, total: updates.append((done, total)))
    assert updates[-1] == (result["model_calls"], result["model_calls"])
    singles = [explain_pair(TrafficEncoder(), prepared, "a", "b", reference=host)
               for host in result["background_hosts"]]
    assert set(result["background_hosts"]) == {"c", "d"}
    assert result["background_size"] == 2
    assert result["model_calls"] == len(encoder.observations)
    for key, output in result["outputs"].items():
        assert output["base_value"] == pytest.approx(np.mean([x["outputs"][key]["base_value"] for x in singles]))
        assert [x["value"] for x in output["contributions"]] == pytest.approx(
            np.mean([[x["value"] for x in item["outputs"][key]["contributions"]] for item in singles], axis=0))
        assert output["base_value"] + sum(x["value"] for x in output["contributions"]) == pytest.approx(output["value"])
    cosine, distance = result["outputs"]["pair_cosine"], result["outputs"]["pair_distance"]
    assert distance["value"] == pytest.approx(1 - cosine["value"])
    assert distance["base_value"] == pytest.approx(1 - cosine["base_value"])
    assert [x["value"] for x in distance["contributions"]] == pytest.approx([-x["value"] for x in cosine["contributions"]])
    assert result["traffic"]["reference"][0]["flows"] == pytest.approx(
        np.mean([item["traffic"]["reference"][0]["flows"] for item in singles]))


def test_exact_explainer_only_receives_occupied_channels(prepared, monkeypatch):
    import shap
    sizes = []
    exact = shap.ExactExplainer

    def record(model, background, **kwargs):
        sizes.append(background.shape[1])
        return exact(model, background, **kwargs)

    monkeypatch.setattr(shap, 'ExactExplainer', record)
    result = explain_pair(TrafficEncoder(), prepared, 'a', 'b', reference='c')
    assert sizes == [3]
    assert result['active_group_keys'] == [0, 1, 5]
    assert result['active_group_count'] == 3
    assert result['group_count'] == 8
    assert result['model_calls'] == 2 ** 3
    # Stable wire keys do not turn the excluded empty channels into SHAP players.
    assert [row['key'] for row in result['outputs']['pair_cosine']['contributions']] == list(range(8))


def test_channels_cover_incident_rows_once_including_other_protocols_and_self_flows():
    flows = pd.DataFrame({'src': ['a'] * 4 + ['b'] * 4 + ['a', 'b'],
                          'dst': ['b'] * 4 + ['a'] * 4 + ['a', 'c'],
                          'proto': ['TCP', '17', '1', 'GRE'] * 2 + ['58', 'TCP']})
    assert channels(flows, 'a').tolist() == list(range(8)) + [2, -1]


def test_service_groups_respect_ports_transport_and_anonymization():
    flows = pd.DataFrame({'src': ['a'] * 10 + ['b'], 'dst': ['b'] * 10 + ['a'],
                          'proto': ['TCP','17','TCP','UDP','TCP','UDP','ICMP','TCP','TCP','UDP','TCP'],
                          'dst_port': ['53','88','443','443','3389','514','443','514','Port00443','65000','22']})
    assert channels(flows, 'a', 'service').tolist() == [0,0,1,1,2,0,3,2,3,3,6]
    with pytest.raises(ValueError):
        channels(flows, 'a', 'unknown')


def test_service_shap_changes_partition_without_changing_model_output(prepared):
    protocol = explain_pair(TrafficEncoder(), prepared, 'a', 'b', grouping='protocol')
    service = explain_pair(TrafficEncoder(), prepared, 'a', 'b', grouping='service')
    assert service['grouping'] == 'service'
    assert service['background_hosts'] == protocol['background_hosts']
    assert service['embeddings'] == protocol['embeddings']
    for key, output in service['outputs'].items():
        assert output['value'] == pytest.approx(protocol['outputs'][key]['value'])
        assert output['base_value'] + sum(row['value'] for row in output['contributions']) == pytest.approx(output['value'])
    assert service['traffic']['a'][0]['ports'] == ['53']
    assert 'инфраструктура' in service['outputs']['pair_cosine']['contributions'][0]['label']


def test_comparison_uses_the_same_seeded_pairs_and_backgrounds(prepared):
    from experiments.model_explanations import compare_groupings
    result = compare_groupings(TrafficEncoder(), prepared, count=2)
    assert len(result['pairs']) == 2
    assert set(result['summary']) == {'service', 'protocol'}
    assert all(len(value['mean_absolute_contributions']['nearest_margin']) == 8 for value in result['summary'].values())
    with pytest.raises(ValueError, match='Not enough observed hosts'):
        compare_groupings(TrafficEncoder(), prepared, count=40)


def test_comparison_shards_keep_the_same_pairs_and_resume_without_repeating_shap(prepared):
    from experiments.model_explanations import compare_groupings
    full = compare_groupings(TrafficEncoder(), prepared, count=4)
    shards = [compare_groupings(TrafficEncoder(), prepared, count=4, shards=2, shard_index=i) for i in range(2)]
    pairs = sorted([pair for shard in shards for pair in shard['pairs']], key=lambda pair: pair['index'])
    for actual, expected in zip(pairs, full['pairs'], strict=True):
        assert (actual['a'], actual['b'], actual['background_hosts'], actual['embeddings_sha256']) == (
            expected['a'], expected['b'], expected['background_hosts'], expected['embeddings_sha256'])
        for grouping in ('protocol', 'service'):
            assert actual['groupings'][grouping]['outputs'] == expected['groupings'][grouping]['outputs']
    encoder = TrafficEncoder()
    resumed = compare_groupings(encoder, prepared, count=4, completed=full['pairs'])
    assert resumed['complete'] and len(encoder.observations) == 1
    damaged = [{**full['pairs'][0], 'embeddings_sha256': 'changed'}]
    with pytest.raises(ValueError, match='Saved comparison'):
        compare_groupings(TrafficEncoder(), prepared, count=4, completed=damaged)


@pytest.mark.parametrize('damage', ['embeddings', 'ranking', 'additivity', 'background'])
def test_comparison_rejects_inconsistent_explanations(prepared, monkeypatch, damage):
    import hashlib
    from experiments import model_explanations as runner
    original = runner.explain_pair
    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        if damage == 'embeddings':
            result['embeddings'][0]['v'][0] += .01
        elif damage == 'ranking':
            result['rank'] = 2
        elif damage == 'additivity':
            result['outputs']['pair_cosine']['contributions'][0]['value'] += .01
        elif kwargs['grouping'] == 'service':
            result['background_hosts'] = []
        result.pop('sha256')
        result['sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return result
    monkeypatch.setattr(runner, 'explain_pair', corrupt)
    with pytest.raises(ValueError):
        runner.compare_groupings(TrafficEncoder(), prepared, count=2)


def test_comparison_aligns_vectors_by_host_id_instead_of_row_position(prepared):
    from experiments.model_explanations import compare_groupings
    flows, hosts, start, end = prepared
    reordered = flows, list(reversed(hosts)), start, end
    original = compare_groupings(TrafficEncoder(), prepared, count=2)
    actual = compare_groupings(TrafficEncoder(), reordered, count=2)
    assert actual['embeddings_sha256'] == original['embeddings_sha256']
    for a, b in zip(actual['pairs'], original['pairs'], strict=True):
        assert (a['a'], a['b'], a['background_hosts']) == (b['a'], b['b'], b['background_hosts'])
        for grouping in ('protocol', 'service'):
            assert a['groupings'][grouping]['outputs'] == b['groupings'][grouping]['outputs']
