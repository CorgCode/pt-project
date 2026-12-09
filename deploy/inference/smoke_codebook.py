"""Check a running Codebook image against real NetFlow and concurrent SHAP.

Fails for substitute adapters/checkpoints. No saved explanation or test encoder
is used. Mount the verified release when starting the image, then pass its URL
and a CSV containing at least three supported hosts to this command.
"""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen

from deploy.inference.codebook_runtime import parameters


def check(url, csv, request_timeout=60, deadline=900):
    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(url.rstrip('/') + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=request_timeout) as response:
            return json.load(response)

    expected = parameters("multiday_codebook")["checkpoint_sha256"]
    assert request('/ready')['version'] == 'multiday-codebook-v1'
    started_at = monotonic()
    prediction = request('/v1/predict', {"csv": csv})
    baseline_seconds = monotonic() - started_at
    provenance = prediction['provenance']
    assert provenance['method'] == 'multiday_codebook'
    assert provenance['checkpoint_sha256'] == expected
    assert provenance['artifact_manifest_sha256']
    rows = prediction['dataset']
    assert len(rows) >= 3 and all(len(row['v']) == 896 and row['norm'] > 0 for row in rows)
    anchor = rows[0]
    def cosine(row):
        return sum(a * b for a, b in zip(anchor['v'], row['v'], strict=True)) / (anchor['norm'] * row['norm'])
    neighbor = max((row for row in rows if row['id'] != anchor['id']), key=cosine)
    job = request('/v1/explanations', {'csv': csv, 'a': anchor['id'], 'b': neighbor['id'], 'grouping': 'service'})
    route = '/v1/explanations/' + job['id']
    end = monotonic() + deadline
    concurrent_seconds = []
    next_prediction = 0
    while monotonic() < end:
        status = request(route)
        assert status['status'] != 'failed', status
        if status['status'] == 'complete':
            break
        # Measure during actual encoder calls, not just worker startup/loading.
        if status.get('completed', 0) > 0 and monotonic() >= next_prediction:
            started_at = monotonic()
            during = request('/v1/predict', {'csv': csv})
            elapsed = monotonic() - started_at
            assert during == prediction, 'SHAP changed the predict adapter or caches'
            if request(route)['status'] == 'running':
                concurrent_seconds.append(elapsed)
            next_prediction = monotonic() + 15
        sleep(.25)
    else:
        raise AssertionError('Real SHAP did not finish before deadline')
    assert concurrent_seconds, 'No predict finished while SHAP was running; use a larger observation'
    assert request('/v1/predict', {'csv': csv}) == prediction, 'SHAP changed later predictions'
    result = status['result']
    assert result['grouping'] == 'service'
    assert result['model']['checkpoint_sha256'] == expected
    assert result['input_sha256'] == provenance['input_sha256']
    assert result['artifact_manifest_sha256'] == provenance['artifact_manifest_sha256']
    assert result['model_calls'] > 1
    assert result['embeddings'] == rows
    assert isclose(result['outputs']['pair_cosine']['value'], cosine(neighbor), abs_tol=1e-8)
    for output in result['outputs'].values():
        assert isclose(output['base_value'] + sum(row['value'] for row in output['contributions']),
                       output['value'], rel_tol=0, abs_tol=1e-8)
    digest = result.pop('sha256')
    assert hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == digest
    return {'checkpoint_sha256': expected, 'hosts': len(rows), 'dimensions': 896,
            'baseline_predict_seconds': baseline_seconds, 'concurrent_predict_seconds': concurrent_seconds,
            'shap_model_calls': result['model_calls'], 'shap_sha256': digest}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.url, args.csv.read_text()), indent=2))
