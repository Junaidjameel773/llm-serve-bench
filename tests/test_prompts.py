import pytest

from llm_serve_bench.cli import main
from llm_serve_bench.prompts import WORDS, make_prompts


def test_prompts_start_with_different_text():
    prompts = make_prompts(200, tokens=50, seed=1)
    assert len({p.split()[0] for p in prompts}) == 200


def test_prompts_have_about_the_target_length():
    # The number at the start counts as one token per digit.
    for i, prompt in enumerate(make_prompts(120, tokens=50, seed=1)):
        assert len(prompt.split()) - 1 + len(str(i)) == 50


def test_very_short_prompts_are_still_different():
    assert len(set(make_prompts(20, tokens=1, seed=1))) == 20


def test_seed_makes_prompts_reproducible():
    assert make_prompts(5, 50, seed=1) == make_prompts(5, 50, seed=1)
    first, second = make_prompts(5, 50, seed=1), make_prompts(5, 50, seed=2)
    assert all(a != b for a, b in zip(first, second, strict=True))


def test_word_list_has_no_duplicates():
    assert len(WORDS) == len(set(WORDS))


@pytest.fixture
def cli_run(fake_llm):
    def go(*flags):
        args = ["run", "--base-url", fake_llm.url, "--model", "fake", "--requests", "4"]
        assert main([*args, *flags]) == 0
        bodies, fake_llm.bodies = fake_llm.bodies, []
        return bodies

    return go


def contents(bodies):
    return sorted(b["messages"][0]["content"] for b in bodies)


def test_request_body(cli_run):
    bodies = cli_run("--prompt-tokens", "30", "--output-tokens", "3", "--ignore-eos")
    assert len(set(contents(bodies))) == 4
    assert all(len(c.split()) == 30 for c in contents(bodies))
    assert all(b["max_tokens"] == 3 and b["ignore_eos"] is True for b in bodies)
    # Servers may reject unknown fields, so it must be absent by default.
    assert all("ignore_eos" not in b for b in cli_run())


def test_cli_seed(cli_run):
    assert contents(cli_run("--seed", "7")) == contents(cli_run("--seed", "7"))
    assert contents(cli_run()) != contents(cli_run())


def test_cli_reports_lengths(cli_run, capsys):
    # The fake server stops after 5 tokens.
    cli_run("--prompt-tokens", "30", "--output-tokens", "8", "--seed", "7")
    out = capsys.readouterr().out
    assert "Prompt tokens  30 to 30 (target 30)" in out
    assert "Short outputs  4 (target 8 tokens)" in out
    assert "Seed           7" in out
    cli_run("--output-tokens", "5")
    assert "Short outputs  0 (target 5 tokens)" in capsys.readouterr().out
