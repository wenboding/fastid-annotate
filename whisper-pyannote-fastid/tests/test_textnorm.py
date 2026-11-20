"""Unit tests for wpf.eval.textnorm (FORMATS section 5)."""
import pytest

from wpf.eval.textnorm import (FILLER_MARKS, FILLER_TAG_RE, detokenize, is_latin_token, normalize, t2s,
                               tokenize)


def test_traditional_to_simplified():
    assert normalize("後臺資料庫") == "后台资料库"  # character-level t2s (no regional phrases)
    assert t2s("這個手機") == "这个手机"
    # Simplified input is unchanged
    assert normalize("今天我们讨论一下") == "今天我们讨论一下"


def test_fullwidth_to_halfwidth_and_lowercase():
    assert normalize("ＰＰＴ文件") == "ppt文件"
    assert normalize("ＡＢＣ　１２３") == "abc 123"
    assert normalize("iPhone和Office") == "iphone和office"
    assert tokenize("ＡＢＣ　１２３") == ["abc", "123"]


def test_punctuation_and_symbols_removed():
    assert normalize("好嗯，咱们今天针对咱们公司。？！") == "好嗯咱们今天针对咱们公司"
    assert normalize("对、嗯…（笑）【音乐】") == "对嗯笑音乐"
    assert normalize("a.b,c;d") == "a b c d"
    assert normalize("$100 + 5% = ok") == "100 5 ok"
    assert normalize("。，？！、") == ""


def test_whitespace_rules():
    assert normalize("今天  我们 讨论\t一下") == "今天我们讨论一下"
    assert normalize("hello   world") == "hello world"
    assert normalize(" ppt 文件 ok ") == "ppt文件ok"
    assert tokenize(" ppt 文件 ok ") == ["ppt", "文", "件", "ok"]


@pytest.mark.parametrize("mark", FILLER_MARKS)
def test_filler_marks_removed(mark):
    assert FILLER_TAG_RE.fullmatch(mark)
    assert normalize(f"今天{mark}我们") == "今天我们"
    assert normalize(mark) == ""
    assert tokenize(f"ok {mark} fine") == ["ok", "fine"]


def test_generic_tags_removed_but_cjk_tags_are_not():
    assert normalize("<noise>嗯<laugh>好<|zh|>") == "嗯好"
    # a tag with CJK inside is not a filler mark: brackets are stripped, characters kept
    assert normalize("<笑声>") == "笑声"
    # stray '<' / '>' are symbols and vanish
    assert normalize("a < b > c") == "a b c"


def test_tokens_cjk_per_char_latin_runs():
    assert tokenize("今天我们讨论一下") == list("今天我们讨论一下")
    assert tokenize("我们用PPT和office365做") == ["我", "们", "用", "ppt", "和", "office365", "做"]
    assert tokenize("don't stop") == ["don't", "stop"]
    assert tokenize("rock 'n' roll") == ["rock", "n", "roll"]
    assert tokenize("it’s") == ["it's"]
    assert tokenize("PtoP、QQ") == ["ptop", "qq"]


def test_digits_kept_as_written():
    assert tokenize("十八到35岁") == ["十", "八", "到", "35", "岁"]
    assert normalize("2024年") == "2024年"


def test_idempotent_and_roundtrip():
    samples = ["好嗯，咱们今天針對咱們公司ＰＰＴ啊。<sil>ok, fine!", "", "   ", "abc", "。，？",
               "就一年轻年轻感会，就年轻呗是吧，嗯。", "cosplay是cos和play"]
    for s in samples:
        n = normalize(s)
        assert normalize(n) == n
        assert tokenize(n) == tokenize(s)
        assert detokenize(tokenize(s)) == n


def test_empty_and_only_fillers():
    assert normalize("") == ""
    assert tokenize("") == []
    assert normalize("<sil><$><%>") == ""
    assert tokenize("  \n ") == []


def test_is_latin_token():
    assert is_latin_token("ok") and is_latin_token("don't") and is_latin_token("365")
    assert not is_latin_token("今") and not is_latin_token("")
