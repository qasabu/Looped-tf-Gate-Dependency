"""The optional nearest-match attention: a row reads the nearest row before it that matches."""

import math
from pathlib import Path

import pytest
import torch
import yaml

from looped import block, plots
from looped.block import CausalSelfAttention, TransformerStack, nearest_match
from looped.model import LoopedTransformer
from looped.run import load_config, results_root, run

YES, NO = 30.0, -30.0  # the score of a row that matches for certain, and of one that certainly does not


def test_the_weights_are_the_definition():
    torch.manual_seed(0)
    scores = torch.randn(2, 3, 7, 7) * 3
    weights, no_match = nearest_match(scores)
    p = torch.sigmoid(scores.double())
    for i in range(7):
        for j in range(7):
            between = (1 - p[..., i, j + 1:i]).prod(dim=-1)        # the rows between j and i do not match
            expected = p[..., i, j] * between if j < i else torch.zeros(2, 3, dtype=torch.double)
            assert torch.allclose(weights[..., i, j].double(), expected, atol=1e-5), (i, j)
        assert torch.allclose(no_match[..., i].double(), (1 - p[..., i, :i]).prod(dim=-1), atol=1e-5)
    assert torch.allclose(weights.sum(dim=-1) + no_match, torch.ones(2, 3, 7), atol=1e-5), "one row or none is read"


def test_a_row_reads_neither_itself_nor_a_later_row():
    weights, _ = nearest_match(torch.full((5, 5), YES))
    assert (weights.triu(0) == 0).all()


def test_if_every_row_matches_a_row_reads_the_row_before_it():
    weights, no_match = nearest_match(torch.full((5, 5), YES))
    assert torch.allclose(weights, torch.eye(5).roll(1, dims=0).tril(-1)), "as with WINDOW=2, without the row itself"
    assert torch.allclose(no_match, torch.tensor([1.0, 0, 0, 0, 0])), "only the first row has no row before it"


@pytest.mark.parametrize("rows", [6, 40, 300])
def test_the_rows_between_do_not_count_if_they_do_not_match(rows):
    scores = torch.full((rows, rows), NO)
    scores[:, 1] = YES                                   # only row 1 matches, for every row that asks
    weights, no_match = nearest_match(scores)
    expected = torch.zeros(rows, rows)
    expected[2:, 1] = 1.0                                # every row after it reads row 1, at any distance
    assert torch.allclose(weights, expected, atol=1e-6)
    assert torch.allclose(no_match[:2], torch.ones(2)) and torch.allclose(no_match[2:], torch.zeros(rows - 2), atol=1e-6)


def test_of_two_rows_that_match_the_nearer_one_is_read():
    scores = torch.full((6, 6), NO)
    scores[:, [1, 3]] = YES
    weights, _ = nearest_match(scores)
    assert torch.allclose(weights[5], torch.tensor([0, 0, 0, 1.0, 0, 0]))
    assert torch.allclose(weights[3], torch.tensor([0, 1.0, 0, 0, 0, 0])), "row 3 does not read itself: it reads row 1"


def test_rows_that_match_far_away_do_not_blur_the_weights():
    """The weights are a difference of two sums of logs. The sums get large when many rows far
    away match; the weights of the rows near by must stay exact."""
    scores = torch.full((300, 300), 40.0)
    scores[:, 250:] = -40.0
    weights, no_match = nearest_match(scores)
    assert torch.allclose(weights[299, 249], torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(weights[299].sum() + no_match[299], torch.tensor(1.0), atol=1e-4)


def test_the_gradient_is_finite_and_reaches_only_the_rows_before():
    torch.manual_seed(0)
    scores = (torch.randn(2, 3, 7, 7) * 3).requires_grad_()
    weights, no_match = nearest_match(scores)
    ((weights * torch.randn_like(weights)).sum() + no_match.sum()).backward()
    assert scores.grad.isfinite().all()
    assert (scores.grad.triu(0) == 0).all(), "the scores of the row itself and of later rows are never used"
    assert (scores.grad.tril(-1) != 0).any()


def attention_with_fixed_match(match: bool, d_model=32, n_head=4):
    """The attention module with query and key set by hand: every row matches for every row,
    or no row matches at all. The values keep their random weights."""
    torch.manual_seed(0)
    attention = CausalSelfAttention(d_model, n_head, attention="nearest").eval()
    with torch.no_grad():
        attention.qkv.weight[:2 * d_model] = 0.0                       # query and key do not depend on the row
        attention.qkv.bias[:d_model] = 4.0                             # query
        attention.qkv.bias[d_model:2 * d_model] = 4.0 if match else -4.0   # key: score +45 or -45
    return attention


def test_the_score_is_the_product_of_query_and_key_with_the_scale_of_the_papers_attention(monkeypatch):
    seen = {}
    monkeypatch.setattr(block, "nearest_match", lambda scores: seen.update(scores=scores) or nearest_match(scores))
    attention = attention_with_fixed_match(True)         # 4 heads of 8 features; query = key = 4 in each feature
    with torch.no_grad():
        attention(torch.randn(1, 3, 32))
    assert torch.allclose(seen["scores"], torch.full((1, 4, 3, 3), 8 * 4.0 * 4.0 / math.sqrt(8)))


def test_the_module_reads_the_row_before_if_every_row_matches():
    attention = attention_with_fixed_match(True)
    x = torch.randn(1, 6, 32)
    two_before, one_before = x.clone(), x.clone()
    two_before[0, 2] += 1.0
    one_before[0, 3] += 1.0
    with torch.no_grad():
        y, y_two, y_one = attention(x), attention(two_before), attention(one_before)
    assert torch.allclose(y[0, 4], y_two[0, 4], atol=1e-6), "row 4 does not read row 2"
    assert not torch.allclose(y[0, 4], y_one[0, 4], atol=1e-3), "row 4 reads row 3"
    assert torch.allclose(y[0, 3], y_one[0, 3], atol=1e-6), "row 3 does not read itself"


def test_the_module_reads_the_empty_row_if_no_row_matches():
    attention = attention_with_fixed_match(False)
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        y = attention(x)
        attention.empty.add_(1.0)
        y_other_empty = attention(x)
    assert torch.allclose(y[0], y[0, :1].expand(6, 32), atol=1e-6), "every row reads the same: the empty row"
    assert not torch.allclose(y, y_other_empty, atol=1e-3)


def test_the_first_row_always_reads_the_empty_row():
    attention = attention_with_fixed_match(True)
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        y = attention(x)
        attention.empty.add_(1.0)
        y_other_empty = attention(x)
    assert not torch.allclose(y[0, 0], y_other_empty[0, 0], atol=1e-3), "no row is before the first one"
    assert torch.allclose(y[0, 1:], y_other_empty[0, 1:], atol=1e-6), "every other row has a row that matches"


def model(**block):
    torch.manual_seed(0)
    return LoopedTransformer(vocab_size=6, embedding="onehot_linear", d_model=32, n_layer=1, n_head=4,
                             gate="none", **block).eval()


def test_a_later_row_never_changes_an_earlier_one():
    x = torch.tensor([[0, 1, 1, 0, 1, 0, 0, 2, 3]])
    changed = x.clone()
    changed[0, 5] = 1
    with torch.no_grad():
        a, b = model(attention="nearest")(x, n_loops=4).logits, model(attention="nearest")(changed, n_loops=4).logits
    assert torch.equal(a[:, 0, :5], b[:, 0, :5])
    assert not torch.equal(a[0, 0, 6], b[0, 0, 6]), "the rows after it see the change in the first loop"


def test_a_row_far_away_can_be_read_in_one_loop_unlike_with_the_window():
    x = torch.tensor([[0, 1, 1, 0, 1, 0, 0, 2, 3]])
    changed = x.clone()
    changed[0, 0] = 1                                    # the first row; the last row is 8 rows after it
    with torch.no_grad():
        for block, reaches in ((dict(attention="nearest"), True), (dict(window=2), False)):
            a, b = model(**block)(x, n_loops=1).logits, model(**block)(changed, n_loops=1).logits
            assert torch.equal(a[0, 0, 8], b[0, 0, 8]) != reaches, block


def test_the_match_is_trained():
    torch.manual_seed(0)
    trained = LoopedTransformer(vocab_size=6, embedding="onehot_linear", d_model=32, n_layer=1, n_head=4,
                                gate="none", attention="nearest")
    trained(torch.tensor([[0, 1, 1, 0, 1, 2, 3]]), n_loops=3).logits[-1, 0, 5].sum().backward()
    query_and_key = trained.stack.blocks[0].attn.qkv.weight.grad[:64]
    assert query_and_key.isfinite().all() and (query_and_key != 0).any()


def test_the_option_adds_one_vector_and_cannot_be_combined_with_the_window():
    names = [name for name, _ in TransformerStack(d_model=32, n_layer=1, n_head=4, attention="nearest").named_parameters()]
    plain = [name for name, _ in TransformerStack(d_model=32, n_layer=1, n_head=4).named_parameters()]
    assert sorted(set(names) - set(plain)) == ["blocks.0.attn.empty"]
    with pytest.raises(AssertionError):
        TransformerStack(d_model=32, n_layer=1, n_head=4, window=2, attention="nearest")
    with pytest.raises(AssertionError):
        TransformerStack(d_model=32, n_layer=1, n_head=4, attention="farthest")
    with pytest.raises(SystemExit):
        run("parity", "none", 0, smoke=True, window=2, attention="nearest")


def test_the_attention_is_in_the_config_and_in_the_folder_name():
    assert load_config("parity", attention="nearest")["model"]["attention"] == "nearest"
    assert "attention" not in load_config("parity")["model"]
    assert results_root(attention="nearest").name == "attention_nearest"
    name = results_root(steps=30000, ownstop=40, loopcost=0.02, wrongstop=1.0, attention="nearest", keep=1000).name
    assert name == "steps_30000_ownstop_40_loopcost_0.02_wrongstop_1_attention_nearest_keep_1000"
    assert results_root(steps=30000, ownstop=40, window=2).name == "steps_30000_ownstop_40_window_2"   # as before


def test_the_figures_draw_such_a_run_as_a_model_of_its_own():
    assert plots.settings_of(Path("results/attention_nearest")) == {"attention": "nearest"}
    settings = plots.settings_of(Path("results/steps_30000_ownstop_40_loopcost_0.02_attention_nearest_keep_1000"))
    assert settings == {"steps": "30000", "ownstop": "40", "loopcost": "0.02", "attention": "nearest", "keep": "1000"}
    assert plots.model_name("fixed_point", settings) == "fixed_point, attention nearest"
    assert plots.loss_setting(settings) == "ownstop 40, loopcost 0.02, keep 1000"   # the attention is not a loss setting
    assert plots.model_name("none", {"steps": "50", "window": "2"}) == "none, window 2"
    assert plots.model_name("none", {"steps": "50"}) == "none"


def test_a_whole_run_with_nearest_match_attention(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metrics = run("parity", "fixed_point", 0, smoke=True, ownstop=6, loopcost=0.02, wrongstop=1.0, attention="nearest")
    run_dir = tmp_path / "results_smoke" / "parity" / "fixed_point" / "seed0"
    assert set(metrics["accuracy"]) == set(plots.STOPPING_RULES)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["model"]["attention"] == "nearest" and "window" not in config["model"]
    assert "stack.blocks.0.attn.empty" in torch.load(run_dir / "model.pt")
    assert (run_dir.parent.parent / "compare.png").exists()
