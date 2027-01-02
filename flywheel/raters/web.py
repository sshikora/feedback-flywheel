"""The rater app's two web apps: one for raters, one for the operator.

Raters reach theirs through a private link, /r/<token>. The operator's shows
progress only, and is served behind Modal's proxy auth. Neither has routes for
events, models or the registry.

When a speaker opens their page with fewer than `PICKS_AHEAD` pick rows left, the
app asks the cycle for the next round, after the page is sent (docs/decisions/0026).
"""

from collections.abc import Callable
from contextlib import suppress
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, Form, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.base import RequestResponseEndpoint

from flywheel.raters import pages
from flywheel.raters.store import MAX_CORRECTION_CHARS, PICKS_AHEAD, Choice, RaterStore

# The token is in the path, so no page may send it on as a referrer.
_HEADERS = {
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}

Score = Annotated[int, Form(ge=1, le=5)]


def _secure(app: FastAPI) -> None:
    @app.middleware("http")
    async def headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.update(_HEADERS)
        return response


def rater_app(
    store: RaterStore,
    language_name: Callable[[str], str],
    ask_for_picks: Callable[[str], None] = lambda language: None,
) -> FastAPI:
    """The raters' app. `ask_for_picks` asks the cycle for a language's next pick round."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    _secure(app)

    def html(text: str, status: int = 200) -> HTMLResponse:
        return HTMLResponse(text, status_code=status)

    @app.get("/r/{token}")
    def home(token: str, background: BackgroundTasks) -> Response:
        rater = store.rater(token)
        if rater is None:
            return html(pages.unknown(), 404)
        language = language_name(rater.language)
        if not rater.accepted_terms:
            return html(pages.terms(token, rater.id, language))
        if store.pick_rows_left(rater) < PICKS_AHEAD and store.ask_for_picks(rater.language):
            background.add_task(ask_for_picks, rater.language)
        item = store.next_task(rater)
        if item is not None:
            return html(pages.task(token, item, language, store.activity().get(rater.id)))
        wait = store.pick_wait(rater.language)
        if wait == "preparing":
            return html(pages.preparing(token))
        return html(pages.today(token) if wait == "today" else pages.done(token))

    @app.get("/r/{token}/work")
    def work(token: str) -> Response:
        rater = store.rater(token)
        if rater is None:
            return html(pages.unknown(), 404)
        if not rater.accepted_terms:
            return RedirectResponse(f"/r/{token}", status_code=303)
        return html(
            pages.work(
                token,
                rater.id,
                language_name(rater.language),
                store.activity().get(rater.id),
                store.report(rater.language),
            )
        )

    @app.post("/r/{token}/terms")
    def accept(token: str) -> Response:
        rater = store.rater(token)
        if rater is None:
            return html(pages.unknown(), 404)
        store.accept_terms(rater.id)
        return RedirectResponse(f"/r/{token}", status_code=303)

    @app.post("/r/{token}/score/{round_name}/{row}")
    def score(token: str, round_name: str, row: str, adequacy: Score, fluency: Score) -> Response:
        rater = store.rater(token)
        if rater is None:
            return html(pages.unknown(), 404)
        if not rater.accepted_terms:
            return RedirectResponse(f"/r/{token}", status_code=303)
        # A closed round or a stale page: show whatever is next.
        with suppress(KeyError):
            store.submit(rater, round_name, row, adequacy, fluency)
        return RedirectResponse(f"/r/{token}", status_code=303)

    @app.post("/r/{token}/pick/{round_name}/{row}")
    def pick(
        token: str,
        round_name: str,
        row: str,
        choice: Annotated[Choice, Form()],
        correction: Annotated[str, Form(max_length=MAX_CORRECTION_CHARS)] = "",
    ) -> Response:
        rater = store.rater(token)
        if rater is None:
            return html(pages.unknown(), 404)
        if not rater.accepted_terms:
            return RedirectResponse(f"/r/{token}", status_code=303)
        with suppress(KeyError):
            store.submit_pick(rater, round_name, row, choice, correction)
        return RedirectResponse(f"/r/{token}", status_code=303)

    return app


def admin_app(store: RaterStore) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    _secure(app)

    @app.get("/")
    def rounds() -> HTMLResponse:
        return HTMLResponse(pages.admin(store.progress(), store.reports()))

    return app
