"""The Flask eval set, authored against symbols (resolved to line spans at build).

~50 questions across the four target types. Cross-reference gold points at the
*caller* method (verified by grepping call sites); behavioral gold points at the
code that handles the described situation. Kept in source (not just the built
JSON) so the rationale for each answer is reviewable and diffable.
"""

from __future__ import annotations

# File path shorthands.
APP = "src/flask/app.py"
HELPERS = "src/flask/helpers.py"
CTX = "src/flask/ctx.py"
CONFIG = "src/flask/config.py"
SESSIONS = "src/flask/sessions.py"
TEMPLATING = "src/flask/templating.py"
BLUEPRINTS = "src/flask/blueprints.py"
SANSIO_BP = "src/flask/sansio/blueprints.py"
SANSIO_APP = "src/flask/sansio/app.py"
SCAFFOLD = "src/flask/sansio/scaffold.py"
VIEWS = "src/flask/views.py"
WRAPPERS = "src/flask/wrappers.py"
JSON_INIT = "src/flask/json/__init__.py"
JSON_PROVIDER = "src/flask/json/provider.py"

# Each entry: (id, type, question, gold=[(file, symbol), ...], note)
RAW_QUESTIONS = [
    # ---------------- definition ----------------
    ("def-url-for", "definition", "Where is the `url_for` helper function defined?",
     [(HELPERS, "url_for")], None),
    ("def-flask-class", "definition", "Where is the `Flask` application class defined?",
     [(APP, "Flask")], None),
    ("def-jsonify", "definition", "Where is `jsonify` defined?",
     [(JSON_INIT, "jsonify")], None),
    ("def-send-file", "definition", "Where is the `send_file` function defined?",
     [(HELPERS, "send_file")], None),
    ("def-render-template", "definition", "Where is `render_template` defined?",
     [(TEMPLATING, "render_template")], None),
    ("def-config-class", "definition", "Where is the `Config` class defined?",
     [(CONFIG, "Config")], None),
    ("def-request-context", "definition", "Where is the `RequestContext` class defined?",
     [(CTX, "RequestContext")], None),
    ("def-appcontext", "definition", "Where is the `AppContext` class defined?",
     [(CTX, "AppContext")], None),
    ("def-flashed-messages", "definition", "Where is `get_flashed_messages` defined?",
     [(HELPERS, "get_flashed_messages")], None),
    ("def-stream-with-context", "definition", "Where is `stream_with_context` defined?",
     [(HELPERS, "stream_with_context")], None),
    ("def-secure-cookie-session-interface", "definition",
     "Where is the `SecureCookieSessionInterface` class defined?",
     [(SESSIONS, "SecureCookieSessionInterface")], None),
    ("def-redirect", "definition", "Where is the `redirect` helper defined?",
     [(HELPERS, "redirect")], None),
    ("def-abort", "definition", "Where is the `abort` function defined?",
     [(HELPERS, "abort")], None),
    ("def-methodview", "definition", "Where is the `MethodView` class defined?",
     [(VIEWS, "MethodView")], None),

    # ---------------- conceptual ----------------
    ("con-dispatch", "conceptual",
     "How does Flask dispatch an incoming request to the correct view function?",
     [(APP, "Flask.dispatch_request"), (APP, "Flask.full_dispatch_request")], None),
    ("con-url-for", "conceptual", "How does `url_for` build a URL for an endpoint?",
     [(APP, "Flask.url_for"), (APP, "Flask.create_url_adapter")], None),
    ("con-exceptions", "conceptual",
     "How does Flask handle exceptions raised while handling a request?",
     [(APP, "Flask.handle_user_exception"), (APP, "Flask.handle_exception")], None),
    ("con-appcontext-lifecycle", "conceptual",
     "How is the application context pushed and popped?",
     [(CTX, "AppContext.push"), (CTX, "AppContext.pop")], None),
    ("con-config-pyfile", "conceptual",
     "How does Flask load configuration from a Python file?",
     [(CONFIG, "Config.from_pyfile"), (CONFIG, "Config.from_object")], None),
    ("con-session-save", "conceptual",
     "How does Flask serialize the session into a cookie?",
     [(SESSIONS, "SecureCookieSessionInterface.save_session")], None),
    ("con-session-open", "conceptual",
     "How does Flask read the session back from the request cookie?",
     [(SESSIONS, "SecureCookieSessionInterface.open_session")], None),
    ("con-render", "conceptual", "How does template rendering actually work internally?",
     [(TEMPLATING, "_render"), (TEMPLATING, "render_template")], None),
    ("con-template-loader", "conceptual",
     "How does Flask choose which Jinja loader to use for templates?",
     [(TEMPLATING, "DispatchingJinjaLoader.get_source"),
      (TEMPLATING, "DispatchingJinjaLoader._iter_loaders")], None),
    ("con-request-context-setup", "conceptual",
     "How is the request context set up for each incoming request?",
     [(CTX, "RequestContext.push"), (APP, "Flask.wsgi_app")], None),
    ("con-before-request", "conceptual",
     "How are `before_request` functions registered and executed?",
     [(SCAFFOLD, "Scaffold.before_request"), (APP, "Flask.preprocess_request")], None),
    ("con-json-serialize", "conceptual",
     "How does Flask serialize Python objects to a JSON response?",
     [(JSON_PROVIDER, "DefaultJSONProvider.response"),
      (JSON_PROVIDER, "DefaultJSONProvider.dumps")], None),
    ("con-static-files", "conceptual", "How does Flask serve static files?",
     [(APP, "Flask.send_static_file")], None),
    ("con-blueprint-register", "conceptual",
     "How does registering a blueprint attach its routes to the app?",
     [(SANSIO_BP, "Blueprint.register"), (SANSIO_APP, "App.register_blueprint")], None),
    ("con-wsgi-app", "conceptual",
     "How does Flask act as a WSGI application when the server calls it?",
     [(APP, "Flask.wsgi_app"), (APP, "Flask.__call__")], None),
    ("con-teardown", "conceptual",
     "How do teardown functions run at the end of a request?",
     [(APP, "Flask.do_teardown_request"), (CTX, "RequestContext.pop")], None),

    # ---------------- cross_reference ----------------
    ("xref-full-dispatch", "cross_reference", "What calls `full_dispatch_request`?",
     [(APP, "Flask.wsgi_app")], "Called in wsgi_app at app.py:1511."),
    ("xref-dispatch", "cross_reference",
     "Where is the Flask app's `dispatch_request` method called?",
     [(APP, "Flask.full_dispatch_request")], "Called in full_dispatch_request at app.py:917."),
    ("xref-preprocess", "cross_reference", "What calls `preprocess_request`?",
     [(APP, "Flask.full_dispatch_request")], "Called at app.py:915."),
    ("xref-handle-user-exception", "cross_reference", "What calls `handle_user_exception`?",
     [(APP, "Flask.full_dispatch_request")], "Called at app.py:919."),
    ("xref-finalize", "cross_reference", "What calls `finalize_request`?",
     [(APP, "Flask.full_dispatch_request"), (APP, "Flask.handle_exception")],
     "Called at app.py:920 and app.py:862."),
    ("xref-process-response", "cross_reference", "What calls `process_response`?",
     [(APP, "Flask.finalize_request")], "Called at app.py:941."),
    ("xref-raise-routing", "cross_reference", "Where is `raise_routing_exception` called?",
     [(APP, "Flask.dispatch_request")], "Called at app.py:891."),
    ("xref-make-response", "cross_reference",
     "Where does Flask call `make_response` to build the final response?",
     [(APP, "Flask.finalize_request"), (HELPERS, "make_response")],
     "app.py:939 (finalize) and helpers.py:185 (helper wrapper)."),
    ("xref-do-teardown-request", "cross_reference", "What calls `do_teardown_request`?",
     [(CTX, "RequestContext.pop")], "Called at ctx.py:410."),

    # ---------------- behavioral ----------------
    ("beh-no-route", "behavioral",
     "What happens when a request URL doesn't match any route?",
     [(APP, "Flask.dispatch_request"), (APP, "Flask.raise_routing_exception")], None),
    ("beh-view-returns-string", "behavioral",
     "What happens when a view returns a string instead of a Response object?",
     [(APP, "Flask.make_response")], None),
    ("beh-http-exception", "behavioral",
     "What happens when an HTTPException is raised inside a view?",
     [(APP, "Flask.handle_user_exception"), (APP, "Flask.handle_http_exception")], None),
    ("beh-abort", "behavioral", "What happens when `abort(404)` is called?",
     [(HELPERS, "abort")], None),
    ("beh-session-modified", "behavioral",
     "What happens to the session cookie when the session is modified during a request?",
     [(SESSIONS, "SecureCookieSessionInterface.save_session"),
      (SESSIONS, "SessionInterface.should_set_cookie")], None),
    ("beh-teardown-raises", "behavioral",
     "What happens when a request's teardown functions need to run after an exception?",
     [(APP, "Flask.do_teardown_request")], None),
    ("beh-json-parse-fail", "behavioral",
     "What happens when parsing a request's JSON body fails?",
     [(WRAPPERS, "Request.on_json_loading_failed")], None),
    ("beh-debug-exception", "behavioral",
     "What happens when an unhandled exception occurs while the app is in debug mode?",
     [(APP, "Flask.handle_exception")], None),
    ("beh-flash", "behavioral", "What happens when `flash()` is called during a request?",
     [(HELPERS, "flash")], None),
    ("beh-options-request", "behavioral",
     "What happens when an OPTIONS request comes in with automatic options enabled?",
     [(APP, "Flask.dispatch_request"), (APP, "Flask.make_default_options_response")], None),
    ("beh-after-request", "behavioral",
     "What happens to the response after the view returns, before it's sent?",
     [(APP, "Flask.process_response"), (APP, "Flask.finalize_request")], None),
    ("beh-teardown-appcontext", "behavioral",
     "What happens when the application context is torn down?",
     [(APP, "Flask.do_teardown_appcontext"), (CTX, "AppContext.pop")], None),
]
