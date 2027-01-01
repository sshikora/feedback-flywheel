"""The rater app's pages: plain HTML forms that work on a phone, with no script.

Every value from the store is escaped. The guide repeats docs/rating-guide.md
with the language's name.
"""

from html import escape

from flywheel.raters.store import MAX_CORRECTION_CHARS, RoundProgress, Task

_STYLE = """
body { font: 17px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 0 auto; padding: 1rem;
       color: #1a1a1a; background: #fafafa; }
h1 { font-size: 1.3rem; } h2 { font-size: 1.05rem; margin-top: 1.5rem; }
.text { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: .75rem;
        margin: .25rem 0 1rem; white-space: pre-wrap; }
.label { font-size: .85rem; color: #555; text-transform: uppercase; letter-spacing: .04em; }
fieldset { border: 0; padding: 0; margin: 0 0 1rem; }
legend { font-weight: 600; margin-bottom: .25rem; }
.scale label { display: block; padding: .45rem .6rem; margin: .2rem 0; background: #fff;
               border: 1px solid #ddd; border-radius: 6px; }
.scale input { margin-right: .5rem; }
button { font: inherit; padding: .6rem 1.4rem; border: 0; border-radius: 6px;
         background: #1f5f99; color: #fff; }
.progress { color: #555; font-size: .9rem; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
td, th { border-bottom: 1px solid #ddd; padding: .35rem; text-align: left; }
details { margin: 1rem 0; }
textarea { font: inherit; width: 100%; box-sizing: border-box; min-height: 5rem;
           padding: .5rem; border: 1px solid #ddd; border-radius: 6px; }
.hint { color: #555; font-size: .9rem; margin: .25rem 0; }
"""

CHOICES = [
    ("a", "A is better"),
    ("b", "B is better"),
    ("both", "Both are equally good"),
    ("neither", "Neither is right"),
]

ADEQUACY = [
    "All of the meaning is there",
    "Most of it, with small details lost or added",
    "The main point is there, but something important is lost or wrong",
    "Only fragments of the meaning are there",
    "None of it, or a different sentence altogether",
]


def _fluency(language: str) -> list[str]:
    return [
        "A native speaker could have written it",
        "Natural, with one or two awkward spots",
        "Understandable, but clearly not natural",
        "Hard to follow",
        f"Not understandable as {language}",
    ]


def page(title: str, body: str, refresh: int | None = None) -> str:
    """A page. With `refresh`, the browser loads it again after that many seconds."""
    again = f"<meta http-equiv='refresh' content='{refresh}'>" if refresh else ""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<meta name='robots' content='noindex'>{again}"
        f"<title>{escape(title)}</title><style>{_STYLE}</style></head>"
        f"<body>{body}</body></html>"
    )


def guide(language: str) -> str:
    def table(rows: list[str]) -> str:
        cells = "".join(
            f"<tr><td>{5 - index}</td><td>{escape(text)}</td></tr>"
            for index, text in enumerate(rows)
        )
        return f"<table>{cells}</table>"

    return (
        f"<p>Each row shows an English sentence and one translation into {escape(language)}. "
        "You won't know which system wrote it, and the same sentence comes up more than once "
        "with different translations. Score what is on the page.</p>"
        "<h2>Adequacy: how much of the meaning survived?</h2>"
        f"{table(ADEQUACY)}"
        f"<h2>Fluency: does it sound like natural {escape(language)}?</h2>"
        f"{table(_fluency(language))}"
        "<p>Judge the two scores separately. A sentence can sound perfectly natural and still "
        "say the wrong thing. Some rows are checks, so you may see a translation that doesn't "
        "match its sentence. Score those the same way. Your first reaction is usually right.</p>"
    )


def pick_guide(language: str) -> str:
    return (
        f"<p>Each row shows an English sentence and two translations into {escape(language)}, "
        "A and B. You won't know which system wrote either. Pick the one that says what the "
        "English says, in natural "
        f"{escape(language)}. If they are equally good, say so.</p>"
        "<p>If the one you picked has a mistake, or neither is right, write the translation "
        "as you would say it in the box. It doesn't need to be perfect, only right and "
        "natural. Leave the box empty when the one you picked is fine. These translations "
        "train the model, so please write only the translation, and nothing private.</p>"
        "<p>Some rows are checks, where one translation is of a different sentence.</p>"
    )


def terms(token: str, rater_id: str, language: str) -> str:
    body = (
        "<h1>Before you start</h1>"
        f"<p>Thank you for helping. You'll score translations from English into "
        f"{escape(language)}, and pick the better of two, one at a time.</p>"
        "<ul>"
        "<li>The sentences are public text, such as news articles and example sentences. "
        "You won't see anything a person typed into the translation app.</li>"
        "<li>Your scores decide which version of the model people get at "
        "translate.moretosay.org, check the translations we train new models on, and test "
        "the automatic judge so your language can improve on its own.</li>"
        "<li>Your picks, and the translations you write, train new versions of the model. "
        "Your translations may come back, word for word or close to it, when the model "
        "translates for people at translate.moretosay.org.</li>"
        "<li>Scores stay out of training, so the tests stay fair. Scores and picks may be "
        "published as totals and averages, never with your name.</li>"
        f"<li>Your name and email aren't asked for or kept. Here you are {escape(rater_id)}. "
        "Anyone with your link can score as you, so keep it to yourself.</li>"
        "<li>You can stop at any time. Ask the person who invited you if you'd like your work "
        "deleted. It's then left out of future training, but models already trained on it "
        "keep what they learned.</li>"
        "</ul>"
        f"<details open><summary>How to score</summary>{guide(language)}</details>"
        f"<details><summary>How to pick</summary>{pick_guide(language)}</details>"
        f"<form method='post' action='/r/{escape(token)}/terms'>"
        "<button type='submit'>I agree, start</button></form>"
    )
    return page("Before you start", body)


def _scale(name: str, labels: list[str]) -> str:
    options = "".join(
        f"<label><input type='radio' name='{name}' value='{5 - index}' required> "
        f"<strong>{5 - index}</strong> {escape(text)}</label>"
        for index, text in enumerate(labels)
    )
    return f"<div class='scale'>{options}</div>"


def task(token: str, item: Task, language: str) -> str:
    if item.alternative is not None:
        return pick(token, item, language)
    action = f"/r/{escape(token)}/score/{escape(item.round)}/{escape(item.row)}"
    body = (
        f"<p class='progress'>{item.done + 1} of {item.total}</p>"
        "<div class='label'>English</div>"
        f"<div class='text' lang='en'>{escape(item.source)}</div>"
        f"<div class='label'>{escape(language)}</div>"
        f"<div class='text'>{escape(item.translation)}</div>"
        f"<form method='post' action='{action}'>"
        "<fieldset><legend>Adequacy: how much of the meaning survived?</legend>"
        f"{_scale('adequacy', ADEQUACY)}</fieldset>"
        f"<fieldset><legend>Fluency: does it sound like natural {escape(language)}?</legend>"
        f"{_scale('fluency', _fluency(language))}</fieldset>"
        "<button type='submit'>Next</button></form>"
        f"<details><summary>How to score</summary>{guide(language)}</details>"
    )
    return page(f"{item.done + 1} of {item.total}", body)


def pick(token: str, item: Task, language: str) -> str:
    assert item.alternative is not None
    action = f"/r/{escape(token)}/pick/{escape(item.round)}/{escape(item.row)}"
    options = "".join(
        f"<label><input type='radio' name='choice' value='{value}' required> {escape(text)}</label>"
        for value, text in CHOICES
    )
    body = (
        f"<p class='progress'>{item.done + 1} of {item.total}</p>"
        "<div class='label'>English</div>"
        f"<div class='text' lang='en'>{escape(item.source)}</div>"
        f"<div class='label'>A</div><div class='text'>{escape(item.translation)}</div>"
        f"<div class='label'>B</div><div class='text'>{escape(item.alternative)}</div>"
        f"<form method='post' action='{action}'>"
        f"<fieldset><legend>Which is the better {escape(language)}?</legend>"
        f"<div class='scale'>{options}</div></fieldset>"
        "<fieldset><legend>Your translation (optional)</legend>"
        "<p class='hint'>If the one you picked has a mistake, or neither is right, write it "
        "as you would say it. Leave this empty if the one you picked is fine.</p>"
        f"<textarea name='correction' maxlength='{MAX_CORRECTION_CHARS}'></textarea>"
        "</fieldset>"
        "<button type='submit'>Next</button></form>"
        f"<details><summary>How to pick</summary>{pick_guide(language)}</details>"
    )
    return page(f"{item.done + 1} of {item.total}", body)


PREPARING_REFRESH_SECONDS = 60


def preparing() -> str:
    """While the next pick round is being made."""
    return page(
        "Next set coming",
        "<h1>The next set is being prepared</h1><p>Thank you for everything so far. "
        "New sentences are being translated for you, which usually takes a few minutes. "
        "This page checks again every minute, so you can leave it open.</p>",
        refresh=PREPARING_REFRESH_SECONDS,
    )


def today() -> str:
    """When the day's pick rounds are used up."""
    return page(
        "Done for today",
        "<h1>Today's set is done, thank you</h1><p>That's everything for today. "
        "More will be here tomorrow: keep this link and come back any time.</p>",
    )


def done() -> str:
    return page(
        "All done",
        "<h1>All done, thank you</h1><p>There is nothing left to do right now. "
        "Keep this link: when a new round opens, it will be here.</p>",
    )


def unknown() -> str:
    return page(
        "Link not recognized",
        "<h1>This link isn't recognized</h1><p>It may have been turned off. "
        "Ask the person who invited you for a new one.</p>",
    )


def admin(rounds: list[RoundProgress]) -> str:
    def rate(value: float | None) -> str:
        return "no checks yet" if value is None else f"{value:.0%}"

    rows = "".join(
        "<tr>"
        f"<td>{escape(r.name)}</td><td>{escape(r.language)}</td><td>{escape(r.purpose)}</td>"
        f"<td>{'closed' if r.closed else 'open'}</td><td>{r.rows}</td>"
        "<td>"
        + (
            "<br>".join(
                f"{escape(rater)}: {count} of {r.rows}, checks {rate(r.check_pass.get(rater))}"
                for rater, count in r.by_rater.items()
            )
            or "not started"
        )
        + "</td></tr>"
        for r in rounds
    )
    body = (
        "<h1>Rating rounds</h1><table><tr><th>Round</th><th>Language</th><th>Purpose</th>"
        f"<th>Status</th><th>Rows</th><th>Raters</th></tr>{rows}</table>"
    )
    return page("Rating rounds", body)
