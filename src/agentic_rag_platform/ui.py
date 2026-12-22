import os
import time

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

UI_TITLE = os.getenv("UI_TITLE", "Agentic RAG Assistant")
UI_SUBTITLE = os.getenv("UI_SUBTITLE", "Ask questions over the indexed document collection.")
UI_CHAT_PLACEHOLDER = os.getenv("UI_CHAT_PLACEHOLDER", "Ask a question...")

st.set_page_config(page_title=UI_TITLE, page_icon="🤖", layout="wide")

st.title(f"🤖 {UI_TITLE}")
st.subheader(UI_SUBTITLE)

# Set target backend API coordinator mapping link
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api/v1/query")
MONITORING_API_URL = os.getenv("MONITORING_API_URL", "http://127.0.0.1:8000/api/v1/monitoring")
MONITORING_API_KEY = os.getenv("MONITORING_API_KEY", "")
# Auth-enabled modes: a scoped API key identifies the UI's service client,
# or a human logs in (JWT stored only in this browser session).
ASSISTANT_API_KEY = os.getenv("ASSISTANT_API_KEY", "")
ASSISTANT_API_URL = os.getenv(
    "ASSISTANT_API_URL",
    API_URL.removesuffix("/api/v1/query") or "http://127.0.0.1:8000",
)


def _auth_headers() -> dict:
    if ASSISTANT_API_KEY:
        return {"X-API-Key": ASSISTANT_API_KEY}
    headers: dict = {}
    access_token = st.session_state.get("access_token")
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    tenant_slug = st.session_state.get("tenant_slug")
    if tenant_slug:
        headers["X-Tenant-Id"] = tenant_slug
    return headers


def _assistant_headers() -> dict:
    return _auth_headers()


def _monitoring_headers() -> dict:
    headers = _auth_headers()
    if headers:
        return headers
    return {"X-API-Key": MONITORING_API_KEY} if MONITORING_API_KEY else {}


def _clear_tokens() -> None:
    for key in ("access_token", "refresh_token", "tenant_slug", "auth_validated_at"):
        st.session_state.pop(key, None)


def _try_refresh() -> bool:
    refresh_token = st.session_state.get("refresh_token")
    if not refresh_token:
        return False
    try:
        with httpx.Client(trust_env=False, proxy=None) as client:
            response = client.post(
                f"{ASSISTANT_API_URL}/auth/refresh",
                json={"refresh_token": refresh_token},
                timeout=10.0,
            )
    except httpx.HTTPError:
        return False
    if response.status_code != 200:
        return False
    payload = response.json()
    st.session_state.access_token = payload["access_token"]
    st.session_state.refresh_token = payload["refresh_token"]
    return True


def _render_login() -> None:
    st.title(UI_TITLE)
    st.subheader("Sign in")
    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        tenant_slug = st.text_input("Tenant slug (optional, if you belong to several)")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        try:
            with httpx.Client(trust_env=False, proxy=None) as client:
                response = client.post(
                    f"{ASSISTANT_API_URL}/auth/login",
                    json={"email": email, "password": password},
                    timeout=10.0,
                )
        except httpx.HTTPError:
            st.error("Could not reach the assistant API. Check that it is running and retry.")
            return
        if response.status_code == 200:
            payload = response.json()
            st.session_state.access_token = payload["access_token"]
            st.session_state.refresh_token = payload["refresh_token"]
            if tenant_slug:
                st.session_state.tenant_slug = tenant_slug.strip()
            st.session_state.auth_validated_at = time.time()
            st.rerun()
        else:
            detail = (
                response.json().get("detail", "Sign-in failed.")
                if response.headers.get("content-type", "").startswith("application/json")
                else "Sign-in failed."
            )
            st.error(detail)


def _ensure_authenticated() -> bool:
    """Gate the app on login when the API requires auth.

    Disabled-auth APIs answer /auth/me anonymously (200), so the probe
    doubles as mode detection: disabled dev flow proceeds with no login,
    enabled APIs get the sign-in form. ASSISTANT_API_KEY bypasses login.
    """
    if ASSISTANT_API_KEY:
        return True

    access_token = st.session_state.get("access_token")
    validated_at = float(st.session_state.get("auth_validated_at", 0.0))
    if access_token and time.time() - validated_at < 60:
        return True

    if access_token:
        try:
            with httpx.Client(trust_env=False, proxy=None) as client:
                response = client.get(
                    f"{ASSISTANT_API_URL}/auth/me",
                    headers=_auth_headers(),
                    timeout=10.0,
                )
        except httpx.HTTPError:
            st.error("Could not reach the assistant API. Check that it is running and retry.")
            return False
        if response.status_code == 200:
            st.session_state.auth_validated_at = time.time()
            me_tenant = response.json().get("tenant_slug")
            if me_tenant and not st.session_state.get("tenant_slug"):
                st.session_state.tenant_slug = me_tenant
            return True
        if not _try_refresh():
            _clear_tokens()
        else:
            st.session_state.auth_validated_at = time.time()
            return True
    else:
        # No token: an anonymous 200 from /auth/me means auth is disabled.
        try:
            with httpx.Client(trust_env=False, proxy=None) as client:
                response = client.get(f"{ASSISTANT_API_URL}/auth/me", timeout=10.0)
        except httpx.HTTPError:
            st.error("Could not reach the assistant API. Check that it is running and retry.")
            return False
        if response.status_code == 200:
            return True

    _render_login()
    return False


def render_monitoring_dashboard() -> None:
    st.title("Request and response monitoring")
    st.caption(
        "Only request metadata and ratings are stored. Prompts and response text are not persisted. "
        "Critic results are an automated quality signal, not ground truth."
    )
    days = st.selectbox(
        "Time period", [7, 30, 90], index=0, format_func=lambda value: f"Last {value} days"
    )

    try:
        with httpx.Client(trust_env=False, proxy=None) as client:
            response = client.get(
                f"{MONITORING_API_URL}/summary",
                params={"days": days},
                headers=_monitoring_headers(),
                timeout=10.0,
            )
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError:
        st.error("Could not load monitoring data. Check that the assistant API is running.")
        return

    summary = data["summary"]
    first_row = st.columns(4)
    first_row[0].metric("Requests", summary["total_requests"])
    first_row[1].metric("Errors", summary["error_count"])
    first_row[2].metric("Average latency", f"{summary['average_latency_ms']:.0f} ms")
    first_row[3].metric("P95 latency", f"{summary['p95_latency_ms']:.0f} ms")

    second_row = st.columns(4)
    second_row[0].metric("Average retrieved chunks", summary["average_retrieved_chunks"])
    second_row[1].metric("Average citations", summary["average_citations"])
    critic_rate = summary["critic_pass_rate_pct"]
    second_row[2].metric(
        "Critic pass rate",
        "Not available" if critic_rate is None else f"{critic_rate:.1f}%",
    )
    second_row[3].metric(
        "Helpful / not helpful",
        f"{summary['positive_feedback']} / {summary['negative_feedback']}",
    )

    completeness = summary.get("completeness_ratio")
    third_row = st.columns(4)
    third_row[0].metric(
        "Usage completeness",
        "Not available"
        if completeness is None
        else f"{completeness * 100:.1f}% "
        f"({summary.get('calls_with_usage', 0)}/{summary.get('total_calls', 0)} calls)",
    )

    st.subheader("Daily activity")
    if data["daily"]:
        st.dataframe(data["daily"], use_container_width=True, hide_index=True)
    else:
        st.info("No requests were recorded in this period.")

    st.subheader("Tokens by task type")
    if data.get("by_task_type"):
        st.dataframe(data["by_task_type"], use_container_width=True, hide_index=True)
    else:
        st.info("No task-type telemetry in this period.")

    st.subheader("Recent requests")
    if data["recent_requests"]:
        display_rows = []
        for event in data["recent_requests"]:
            display_rows.append(
                {
                    "Time (UTC)": event["occurred_at"],
                    "Request ID": event["request_id"][:8],
                    "Route": event["route"],
                    "Status": event["status_code"],
                    "Latency (ms)": event["latency_ms"],
                    "Retrieved chunks": event["retrieved_chunks"],
                    "Citations": event["citation_count"],
                    "Critic passed": event["critic_passed"],
                    "Task type": event["task_type"],
                    "Rating": event["rating"],
                }
            )
        st.dataframe(display_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No recent requests.")


def _studio_request(method: str, path: str, json_body=None):
    """Studio API call returning (status, payload); (None, {}) on transport error."""
    try:
        with httpx.Client(trust_env=False, proxy=None) as client:
            response = client.request(
                method,
                f"{ASSISTANT_API_URL}/api/v1/agents{path}",
                json=json_body,
                headers=_auth_headers(),
                timeout=120.0,
            )
        payload = (
            response.json()
            if response.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        return response.status_code, payload if isinstance(payload, dict) else {}
    except httpx.HTTPError:
        return None, {}


def _studio_detail(payload: dict, fallback: str) -> str:
    detail = payload.get("detail")
    if isinstance(detail, dict):
        message = detail.get("message") or fallback
        issues = detail.get("issues") or []
        if issues:
            lines = "; ".join(
                f"{issue.get('field', '?')}: {issue.get('reason', '?')}" for issue in issues
            )
            return f"{message} ({lines})"
        return str(message)
    return str(detail) if detail else fallback


def render_agent_studio() -> None:
    st.title("Agent Studio")
    st.caption(
        "Create governed agents from a plain-text description. Drafts are validated, "
        "sandboxed, and published by a second person before they can run."
    )

    # --- Wizard: text (and/or template choice) -> draft -------------------
    st.subheader("Create an agent")
    wizard_text = st.text_area(
        "Describe the agent you need",
        key="studio_wizard_text",
        placeholder="e.g. Answer support questions about the project from the kb-main source…",
    )
    template_choice = st.selectbox(
        "Template",
        ["Auto", "qa_retrieval", "summarise", "extract_structured"],
        index=0,
    )
    if st.button("Create draft", key="studio_create"):
        if not wizard_text.strip():
            st.error("Describe the agent first.")
        else:
            status, payload = _studio_request(
                "POST",
                "",
                {
                    "text": wizard_text,
                    "template_id": None if template_choice == "Auto" else template_choice,
                },
            )
            if status == 201 and payload.get("status") == "draft":
                st.session_state["studio_editor"] = payload.get("spec", {}).get("spec", {})
                st.success(
                    f"Draft created: {payload.get('name')}@{payload.get('version')} "
                    "(status draft). Validate and sandbox it below."
                )
            elif status == 200 and payload.get("status") == "clarifying_questions":
                st.info("More detail needed:")
                for question in payload.get("questions", []):
                    st.write(f"- {question}")
            elif status is None:
                st.error("Could not reach the assistant API. Check that it is running.")
            else:
                st.error(_studio_detail(payload, "Creation was rejected."))

    # --- Draft editor: bounded spec JSON -> new draft version -------------
    st.subheader("Draft editor")
    import json as _json

    editor_value = st.session_state.get("studio_editor", {})
    editor_text = st.text_area(
        "AgentSpec JSON (publishing fields are server-managed; edits create a new draft)",
        value=_json.dumps(editor_value, indent=2) if editor_value else "{}",
        key="studio_editor_text",
        height=220,
    )
    if st.button("Save as new draft", key="studio_save_draft"):
        try:
            parsed = _json.loads(editor_text)
        except ValueError:
            st.error("Editor content is not valid JSON.")
            parsed = None
        if parsed is not None:
            status, payload = _studio_request("POST", "/drafts", {"spec": parsed})
            if status == 201:
                st.success(f"Draft saved: {payload.get('name')}@{payload.get('version')}.")
                st.session_state["studio_editor"] = payload.get("spec", {})
                st.rerun()
            elif status is None:
                st.error("Could not reach the assistant API. Check that it is running.")
            else:
                st.error(_studio_detail(payload, "Draft was rejected."))

    # --- Agent browser + lifecycle actions ---------------------------------
    st.subheader("Agents")
    status, payload = _studio_request("GET", "")
    if status is None:
        st.error("Could not reach the assistant API. Check that it is running.")
        return
    if status != 200:
        st.error(_studio_detail(payload, "Could not list agents."))
        return
    agents = payload.get("agents", [])
    if not agents:
        st.info("No agents yet for this tenant.")
        return
    agent_names = [entry["name"] for entry in agents]
    selected_name = st.selectbox("Agent", agent_names, key="studio_agent")
    selected_entry = next(e for e in agents if e["name"] == selected_name)
    version_options = [v["version"] for v in selected_entry["versions"]]
    selected_version = st.selectbox("Version", version_options, key="studio_version")
    selected = next(v for v in selected_entry["versions"] if v["version"] == selected_version)
    st.caption(
        f"Status: {selected['status']} · template: {selected['template_id']} · "
        f"current: {selected_entry.get('current_version') or '-'} · "
        f"created by: {selected.get('created_by') or '-'}"
    )

    base = f"/{selected_name}/{selected_version}"

    def _action(label, key, method, path, success_text, json_body=None):
        if st.button(label, key=key):
            action_status, action_payload = _studio_request(method, path, json_body)
            if action_status is not None and action_status < 300:
                st.success(success_text)
                st.rerun()
            elif action_status is None:
                st.error("Could not reach the assistant API. Check that it is running.")
            else:
                st.error(_studio_detail(action_payload, "Action failed."))

    col_validate, col_sandbox, col_submit = st.columns(3)
    with col_validate:
        _action("Validate", "studio_validate", "POST", f"{base}/validate", "Validated.")
    with col_sandbox:
        _action("Run sandbox", "studio_sandbox", "POST", f"{base}/sandbox", "Sandbox run complete.")
    with col_submit:
        _action(
            "Submit for approval",
            "studio_submit",
            "POST",
            f"{base}/submit",
            "Submitted for approval.",
        )

    # Sandbox evidence for the selected version.
    status, payload = _studio_request("GET", f"{base}/sandbox")
    if status == 200:
        st.subheader("Latest sandbox evidence")
        totals = payload.get("totals", {})
        evidence_cols = st.columns(4)
        evidence_cols[0].metric("Gate", payload.get("status", "-"))
        evidence_cols[1].metric(
            "Cases passed", f"{totals.get('cases_passed', 0)}/{totals.get('cases', 0)}"
        )
        evidence_cols[2].metric(
            "Tokens (in/out)", f"{totals.get('tokens_in', 0)}/{totals.get('tokens_out', 0)}"
        )
        evidence_cols[3].metric("Cost class", payload.get("cost_class", "-"))
        if payload.get("cases"):
            st.dataframe(payload["cases"], use_container_width=True, hide_index=True)
    elif status == 404:
        st.caption("No sandbox run recorded for this version yet.")

    col_publish, col_reject, col_disable, col_rollback = st.columns(4)
    with col_publish:
        _action("Publish", "studio_publish", "POST", f"{base}/publish", "Published.")
    with col_reject:
        _action("Reject", "studio_reject", "POST", f"{base}/reject", "Rejected.")
    with col_disable:
        _action("Disable", "studio_disable", "POST", f"{base}/disable", "Disabled.")
    with col_rollback:
        _action(
            "Roll back",
            "studio_rollback",
            "POST",
            f"/{selected_name}/rollback",
            "Rolled back.",
            {"to_version": None},
        )

    # --- Approval queue ------------------------------------------------------
    st.subheader("Approval queue")
    pending = [
        (entry["name"], version["version"])
        for entry in agents
        for version in entry["versions"]
        if version["status"] == "pending_approval"
    ]
    if not pending:
        st.info("Nothing is waiting for approval.")
    for agent_name, agent_version in pending:
        q_col, pub_col, rej_col = st.columns([3, 1, 1])
        q_col.write(f"{agent_name}@{agent_version}")
        if pub_col.button("Publish", key=f"queue_publish_{agent_name}_{agent_version}"):
            action_status, action_payload = _studio_request(
                "POST", f"/{agent_name}/{agent_version}/publish"
            )
            if action_status is not None and action_status < 300:
                st.success(f"Published {agent_name}@{agent_version}.")
                st.rerun()
            else:
                st.error(_studio_detail(action_payload, "Publish failed."))
        if rej_col.button("Reject", key=f"queue_reject_{agent_name}_{agent_version}"):
            action_status, action_payload = _studio_request(
                "POST", f"/{agent_name}/{agent_version}/reject"
            )
            if action_status is not None and action_status < 300:
                st.success(f"Rejected {agent_name}@{agent_version}.")
                st.rerun()
            else:
                st.error(_studio_detail(action_payload, "Reject failed."))

    # --- Usage / monitor -------------------------------------------------------
    st.subheader("Usage")
    if st.button("Load usage", key="studio_usage"):
        usage_status, usage_payload = _studio_request("GET", f"/{selected_name}/usage")
        if usage_status == 200:
            totals = usage_payload.get("totals", {})
            usage_cols = st.columns(4)
            usage_cols[0].metric("Calls", totals.get("calls", 0))
            usage_cols[1].metric("Refusals", totals.get("refusals", 0))
            usage_cols[2].metric(
                "Tokens (in/out)", f"{totals.get('tokens_in', 0)}/{totals.get('tokens_out', 0)}"
            )
            usage_cols[3].metric("Avg latency (ms)", f"{totals.get('average_latency_ms', 0):.0f}")
            if usage_payload.get("versions"):
                st.dataframe(
                    [{"version": v, **stats} for v, stats in usage_payload["versions"].items()],
                    use_container_width=True,
                    hide_index=True,
                )
        elif usage_status == 403:
            st.info("Usage requires the monitor:read scope.")
        elif usage_status is None:
            st.error("Could not reach the assistant API. Check that it is running.")
        else:
            st.error(_studio_detail(usage_payload, "Could not load usage."))


def render_feedback_for(chat: dict) -> None:
    """Render rating controls for one assistant answer, in place.

    Called inside that answer's chat bubble (history loop and live
    turn) so each prompt stays attached to its own answer; every
    unrated assistant answer can be rated, not just the latest (L2).
    """
    request_id = chat.get("request_id")
    if chat.get("role") != "assistant" or not request_id or chat.get("rating"):
        return

    st.caption("Was this answer helpful?")
    helpful, not_helpful = st.columns(2)
    rating = None
    if helpful.button("👍 Helpful", key=f"rating_up_{request_id}"):
        rating = "up"
    elif not_helpful.button("👎 Not helpful", key=f"rating_down_{request_id}"):
        rating = "down"

    if rating:
        try:
            with httpx.Client(trust_env=False, proxy=None) as client:
                response = client.post(
                    f"{MONITORING_API_URL}/ratings",
                    json={"request_id": request_id, "rating": rating},
                    headers=_monitoring_headers(),
                    timeout=10.0,
                )
            response.raise_for_status()
            chat["rating"] = rating
            st.rerun()
        except httpx.HTTPError:
            st.error("Could not save your rating. Please try again.")


if not _ensure_authenticated():
    st.stop()

if st.session_state.get("access_token"):
    if st.sidebar.button("Log out"):
        _clear_tokens()
        st.session_state.chat_history = []
        st.rerun()

selected_view = st.sidebar.radio("View", ["Chat", "Monitoring", "Agent Studio"])
if selected_view == "Monitoring":
    render_monitoring_dashboard()
    st.stop()
if selected_view == "Agent Studio":
    render_agent_studio()
    st.stop()

# Initialize interactive chat session variables memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display interactive historically processed panels
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.write(chat["text"])
        if chat.get("role") == "assistant" and chat.get("sources"):
            with st.expander("Sources used"):
                for source in chat["sources"]:
                    st.write(
                        f"- {source['title']} ({source['source']}, chunk {source['chunk_index']})"
                    )
        render_feedback_for(chat)

# Target prompt workspace text collection bar
user_prompt = st.chat_input(UI_CHAT_PLACEHOLDER)

if user_prompt:
    # 1. Print human message entry immediately to the screen
    st.session_state.chat_history.append({"role": "user", "text": user_prompt})
    with st.chat_message("user"):
        st.write(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document collection and checking the answer..."):
            try:
                with httpx.Client(trust_env=False, proxy=None) as client:
                    response = client.post(
                        API_URL,
                        json={"query": user_prompt},
                        headers=_assistant_headers(),
                        timeout=180.0,
                    )

                if response.status_code == 200:
                    payload = response.json()
                    answer_text = payload.get("generation", "No text generated.")
                    request_id = response.headers.get("X-Request-ID")

                    st.write(answer_text)
                    entry = {
                        "role": "assistant",
                        "text": answer_text,
                        "request_id": request_id,
                        "sources": payload.get("sources") or [],
                    }
                    st.session_state.chat_history.append(entry)

                    if payload.get("sources"):
                        with st.expander("Sources used"):
                            for source in payload["sources"]:
                                st.write(
                                    f"- {source['title']} "
                                    f"({source['source']}, chunk {source['chunk_index']})"
                                )
                    render_feedback_for(entry)
                elif (
                    response.status_code == 401
                    and st.session_state.get("access_token")
                    and not ASSISTANT_API_KEY
                ):
                    _clear_tokens()
                    st.error("Your session expired. Please sign in again.")
                    st.rerun()
                else:
                    st.error(
                        f"The assistant could not complete this request "
                        f"(HTTP {response.status_code}). Please try again."
                    )
            except httpx.TimeoutException:
                st.error("The request timed out. Please try again.")
            except httpx.HTTPError:
                st.error("Could not reach the assistant API. Check that it is running and retry.")
