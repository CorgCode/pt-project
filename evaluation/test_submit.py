import json
import shutil

import pandas as pd
import pytest

from evaluation import submit


@pytest.fixture
def board(tmp_path, monkeypatch, processed, reference):
    monkeypatch.delenv("PT_DATA", raising=False)
    root = tmp_path / "scoreboard"
    shutil.copytree(processed, root / "data" / "processed")
    shutil.copytree(reference, root / "data" / "reference")
    monkeypatch.setattr(submit, "BOARD", root)
    monkeypatch.setattr(submit, "DATA", root / "data")
    monkeypatch.setattr(submit, "SUBMISSIONS", root / "submissions")
    monkeypatch.setattr(submit, "RESULTS", root / "results")
    monkeypatch.setattr(submit, "N_BOOT", 0)
    return root


def _card(d):
    """Заполненная карточка метода — без неё отправку не принимают."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "README.md").write_text("# m\n\n" + "".join(f"## {h}\n\nтекст\n\n" for h in submit.CARD_SECTIONS),
                                 encoding="utf-8")


def _scores(board):
    for d in sorted((board / "submissions").iterdir()):
        submit.score(d)
    submit.render()


def test_builtin_methods_land_in_the_table_with_a_leader(board):
    submit.builtin(["random", "behavioral", "graph_spectral"])
    _scores(board)
    md = (board / "README.md").read_text(encoding="utf-8")
    assert "| 1 | [`" in md and "**" in md and "chance level" in md
    assert "*[`random`](" in md                                    # ориентир, а не участник
    r = json.loads((board / "results" / "behavioral.json").read_text())
    assert "identity_top1" in r["metrics"] and any(s["metric"] == "identity_top1" for s in r["summary"])
    assert set(pd.read_csv(board / "scoreboard.csv").method) == {"random", "behavioral", "graph_spectral"}


def test_fresh_results_are_not_recomputed_and_stale_ones_are(board):
    submit.builtin(["behavioral"])
    d = board / "submissions" / "behavioral"
    submit.score(d)
    assert submit.is_fresh(d)
    (d / "test.csv").unlink()                                      # отправка изменилась
    assert not submit.is_fresh(d)


def test_removed_submission_disappears_from_the_table(board):
    submit.builtin(["random", "behavioral"])
    _scores(board)
    shutil.rmtree(board / "submissions" / "random")
    submit.render()
    assert not (board / "results" / "random.json").exists()
    assert "[`random`]" not in (board / "README.md").read_text(encoding="utf-8")


def test_broken_submission_is_refused(board):
    d = board / "submissions" / "bad"
    _card(d)
    pd.DataFrame({"host_id": ["a", "a"], "emb_0": [1.0, 2.0]}).to_csv(d / "embeddings.csv", index=False)
    with pytest.raises(ValueError, match="повторяющиеся host_id"):
        submit.score(d)


def test_method_template_trains_saves_and_lands_in_the_table(board, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("template_method", submit.ROOT / "scoreboard" / "template_method.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    monkeypatch.setattr(tm, "ROOT", board.parent)               # board = <tmp>/scoreboard
    d = board / "submissions" / tm.NAME
    with pytest.raises(SystemExit, match="Заполни карточку"):  # первый запуск кладёт заготовку карточки
        tm.main()
    assert "TODO" in (d / "README.md").read_text(encoding="utf-8")
    _card(d)
    tm.main()
    assert (d / "embeddings.csv").exists() and (d / "test.csv").exists() and (d / "SHARED_COORDINATES").exists()
    assert f"`{tm.NAME}`" in (board / "README.md").read_text(encoding="utf-8")


def test_submission_without_validation_hosts_is_scored_without_learned_links(board):
    import pandas as pd
    hosts = pd.read_csv(board / "data" / "reference" / "test" / "eval_hosts.csv", dtype=str)["host_id"]
    f = pd.read_csv(board / "data" / "reference" / "test" / "features.csv", dtype={"host_id": str}).set_index("host_id")
    val = board / "data" / "reference" / "validation" / "eval_hosts.csv"
    val.write_text(val.read_text() + "ghost-host-only-in-validation\n")   # хост, которого нет в эмбеддинге
    d = board / "submissions" / "ceiling"
    _card(d)
    f.loc[hosts].rename(columns=lambda c: c.replace("ref_", "emb_")).to_csv(d / "embeddings.csv")
    r = submit.score(d)
    assert "link_learned_roc_auc" not in r["metrics"] and "link_roc_auc" in r["metrics"]


def test_submission_needs_a_filled_card(board):
    submit.builtin(["behavioral"])
    d = board / "submissions" / "behavioral"
    (d / "README.md").unlink()
    with pytest.raises(ValueError, match="нет карточки"):
        submit.score(d)
    (d / "README.md").write_text((submit.ROOT / "scoreboard" / "CARD_TEMPLATE.md").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="заполни разделы Кратко"):
        submit.score(d)


def test_table_links_each_method_to_its_card(board):
    submit.builtin(["random", "behavioral"])
    _scores(board)
    md = (board / "README.md").read_text(encoding="utf-8")
    assert "[`behavioral`](" + submit.CARD_URL.format("behavioral") + ")" in md


def test_tikhon_metrics_are_columns_outside_the_score(board):
    submit.builtin(["random", "behavioral"])
    _scores(board)
    md = (board / "README.md").read_text(encoding="utf-8")
    head = next(line for line in md.splitlines() if line.startswith("| # |"))
    assert head.endswith("| Tikhon LP, MRR* | Tikhon transfer, MRR* | Tikhon soft transfer, MRR* |") and "в score не входят" in md


def test_builtin_skips_methods_already_trained_on_same_data(board, capsys):
    submit.builtin(["behavioral"])
    first = (board / "submissions" / "behavioral" / "embeddings.csv").stat().st_mtime_ns
    submit.builtin(["behavioral"])
    assert "пропускаю: behavioral" in capsys.readouterr().out
    assert (board / "submissions" / "behavioral" / "embeddings.csv").stat().st_mtime_ns == first
    submit.builtin(["behavioral"], force=True)
    assert (board / "submissions" / "behavioral" / "embeddings.csv").stat().st_mtime_ns != first


def test_builtin_in_two_processes_gives_same_vectors(board, tmp_path):
    submit.builtin(["behavioral", "graph_spectral"])
    one = {m: (board / "submissions" / m / "embeddings.csv").read_text() for m in ("behavioral", "graph_spectral")}
    submit.builtin(["behavioral", "graph_spectral"], jobs=2, force=True)
    for m, text in one.items():
        assert (board / "submissions" / m / "embeddings.csv").read_text() == text


def test_result_goes_stale_when_evaluation_code_changes(board, monkeypatch, tmp_path):
    submit.builtin(["random"])
    d = board / "submissions" / "random"
    submit.score(d)
    assert submit.is_fresh(d)
    extra = tmp_path / "metric.py"
    extra.write_text("x = 1\n")
    monkeypatch.setattr(submit, "_evaluation_code", lambda: [extra])
    assert not submit.is_fresh(d)


def test_builtin_vectors_stay_out_of_git_and_old_results_are_marked(board, monkeypatch, tmp_path):
    submit.builtin(["random", "behavioral"])
    for m in ("random", "behavioral"):
        assert (board / "submissions" / m / ".gitignore").read_text() == "*.csv\n"   # векторы — локально
    _scores(board)
    assert "†" not in (board / "README.md").read_text(encoding="utf-8")
    for f in (board / "submissions" / "behavioral").glob("*.csv"):                    # как после git clone
        f.unlink()
    extra = tmp_path / "metric.py"
    extra.write_text("x = 1\n")
    monkeypatch.setattr(submit, "_evaluation_code", lambda: [extra])                  # оценка поменялась
    submit.render()
    md = (board / "README.md").read_text(encoding="utf-8")
    assert "`behavioral`](" in md and "† — оценено прежней версией оценки" in md     # результат виден, но помечен


def test_separate_board_keeps_repository_results_untouched(board, tmp_path, monkeypatch):
    separate = tmp_path / "late-board"
    shutil.copytree(board / "data", separate / "data")
    original = submit.ROOT / "scoreboard/README.md"
    before = original.read_bytes()
    monkeypatch.setattr("sys.argv", ["evaluation.submit", "--board", str(separate), "--builtin", "random", "--jobs", "1"])
    submit.main()
    assert (separate / "results/random.json").is_file()
    assert (separate / "scoreboard.csv").is_file()
    assert not (board / "results").exists()
    assert original.read_bytes() == before


@pytest.mark.parametrize("present", [False, True])
def test_declared_day90_cannot_be_missing_or_from_another_protocol(board, present):
    ref = board / "data/reference"
    path = ref / "test/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["windows"]["test_day90"] = {"start": 7734600, "end": 7738200}
    path.write_text(json.dumps(manifest))
    if present:
        later = ref / "test_day90"
        later.mkdir()
        (later / "manifest.json").write_text(json.dumps({"windows": {"test": {"start": 0, "end": 1}}}))
    with pytest.raises((FileNotFoundError, ValueError), match="test_day90"):
        submit.test_windows()


def test_parallel_cli_uses_selected_board_and_keeps_default_results(board, monkeypatch):
    import hashlib
    submit.builtin(["random", "behavioral"])
    default = submit.ROOT / "scoreboard"
    def default_hashes():
        paths = [default / "README.md", default / "scoreboard.csv", *(default / "results").glob("*.json")]
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    before = default_hashes()
    monkeypatch.setattr("sys.argv", ["evaluation.submit", "--board", str(board), "--all", "--jobs", "2", "--force"])
    submit.main()
    expected = hashlib.sha256((board / "data/reference/test/features.csv").read_bytes()).hexdigest()
    for name in ("random", "behavioral"):
        result = json.loads((board / "results" / (name + ".json")).read_text())
        assert result["n_bootstrap"] == 0
        assert result["reference_info"]["features_sha256"] == expected
    assert default_hashes() == before


@pytest.mark.parametrize("damage", ["missing", "windows", "pipeline_manifest_sha256", "cohort_sha256", "seed", "split"])
def test_validation_from_another_run_is_rejected_before_fitting(board, monkeypatch, damage):
    submit.builtin(["random"])
    path = board / "data/reference/validation/manifest.json"
    manifest = json.loads(path.read_text())
    if damage == "missing":
        path.unlink()
    else:
        manifest[damage] = {} if damage == "windows" else "another-run"
        path.write_text(json.dumps(manifest))
    def never_fit(*args, **kwargs):
        pytest.fail("the evaluator must not fit on incompatible validation")
    monkeypatch.setattr(submit, "run", never_fit)
    with pytest.raises((FileNotFoundError, ValueError), match="validation"):
        submit.score(board / "submissions/random")
    assert not (board / "results/random.json").exists()


def test_validation_manifest_changes_invalidate_cached_scores(board):
    submit.builtin(["random"])
    folder = board / "submissions/random"
    submit.score(folder)
    assert submit.is_fresh(folder)
    previous_code = submit._code_sha256()
    path = board / "data/reference/validation/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files_sha256"]["edges.csv"] = "changed-validation-edges"
    path.write_text(json.dumps(manifest))
    assert not submit.is_fresh(folder)
    assert submit._code_sha256() != previous_code
