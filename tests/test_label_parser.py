import pandas as pd
import pytest

from src.data.label_parser import parse_label_file
from src.data.labels import apply_label_strategy


def _write_label_file(tmp_path, rows):
    p = tmp_path / "labelResultAll.txt"
    with open(p, "w") as f:
        f.write("ID\ttext,image\n")
        for sid, t, i in rows:
            f.write(f"{sid}\t{t},{i}\n")
    return p


def test_parse_valid(tmp_path):
    p = _write_label_file(tmp_path, [(1, "positive", "negative"),
                                     (2, "neutral", "neutral")])
    df = parse_label_file(p)
    assert len(df) == 2
    assert df.iloc[0]["text_label"] == "positive"
    assert df.iloc[0]["image_label"] == "negative"


def test_parse_rejects_bad_label(tmp_path):
    p = _write_label_file(tmp_path, [(1, "positive", "neutral"),
                                     (2, "happy", "neutral")])
    with pytest.raises(ValueError):
        parse_label_file(p)


def test_parse_rejects_duplicate_ids(tmp_path):
    p = _write_label_file(tmp_path, [(1, "positive", "neutral"),
                                     (1, "negative", "neutral")])
    with pytest.raises(ValueError):
        parse_label_file(p)


def test_parse_rejects_malformed_row(tmp_path):
    p = tmp_path / "labelResultAll.txt"
    p.write_text("ID\ttext,image\nabc\tpositive,neutral\n")
    with pytest.raises(ValueError):
        parse_label_file(p)


@pytest.fixture
def small_df():
    return pd.DataFrame({
        "sample_id": [1, 2, 3, 4, 5, 6],
        "text_label": ["positive", "neutral", "negative", "positive", "neutral", "negative"],
        "image_label": ["positive", "neutral", "positive", "negative", "negative", "positive"],
    })


def test_consistent_strategy(small_df):
    out = apply_label_strategy(small_df, "consistent", {"negative": 0, "neutral": 1, "positive": 2})
    # kept: id1 (pos,pos), id2 (neu,neu) -> 2 samples
    assert set(out["sample_id"]) == {1, 2}
    assert set(out["target_label"]) == {"positive", "neutral"}


def test_xu_mao_strategy(small_df):
    out = apply_label_strategy(small_df, "xu_mao", {"negative": 0, "neutral": 1, "positive": 2})
    # id1 pos/pos->pos; id2 neu/neu->neu; id3 neg/pos->drop; id4 pos/neg->drop;
    # id5 neu/neg->neg; id6 neg/pos->drop
    assert set(out["sample_id"]) == {1, 2, 5}
    assert out.set_index("sample_id").loc[5, "target_label"] == "negative"


def test_text_strategy(small_df):
    out = apply_label_strategy(small_df, "text", {"negative": 0, "neutral": 1, "positive": 2})
    assert len(out) == 6
    assert out.set_index("sample_id").loc[1, "target"] == 2  # positive->2
    assert out.set_index("sample_id").loc[3, "target"] == 0  # negative->0
