# Expense Approval App (INR · Invite-Only · Starter Tier Ready)

Unified, invite-only expense approval web app powered by Google ADK 2.0's in-process graph `Workflow`—running the **Google Sign-In page**, **Employee Submit Expense form**, **Manager Approval Dashboard**, and **AI Risk Reviewer** together as one FastAPI application with **no Vertex AI Agent Runtime dependency** (fits Google Cloud's no-cost Cloud Run Starter Tier).

## How It Works

1. **Invite-only Google Sign-In:** Only people whose Google email is listed in `MANAGER_EMAILS` or `EMPLOYEE_EMAILS` can sign in. Everyone else is refused.
2. **Employee Submit Form:** Signed-in employees can only submit claims through the **Submit Expense** form (`POST /api/expenses`). Their email comes automatically from their Google login.
3. **Privacy First:** Aadhaar, PAN, SSN, and credit-card numbers are removed *before* the claim enters the workflow, so originals are never stored in session history or logs.
4. **Security & Date Checks:** Every field of every claim (including category, date, and small claims) is checked for suspicious attack instructions. Invalid or future dates are rejected.
5. **Rupee (`₹`) Policy:**
   - Clean INR claims strictly under **`₹2,000`** are approved automatically (zero AI calls).
   - INR claims of **`₹2,000` or more** and **all non-INR claims** (any amount) go to a manager.
   - If Gemini is unavailable or fails, the claim is still sent to a manager clearly marked **`not reviewed by AI`**.
6. **Manager Approvals:** Only signed-in managers can approve or reject claims through the dashboard. The reviewer's name comes strictly from their Google login, and **nobody can approve their own claim** (checked by email).
7. **Locked Down API:** Raw ADK/A2A/reasoning_engine endpoints (`/run`, `/run_sse`, `/apps/*`, `/a2a/*`, `/api/reasoning_engine`) are turned off for everyone, including managers.

## Local Quick Start

```bash
cp .env.example .env
# Edit .env with GOOGLE_OAUTH_CLIENT_ID, MANAGER_EMAILS, EMPLOYEE_EMAILS, SESSION_SECRET
uv sync
uv run uvicorn app.fast_api_app:app --host 127.0.0.1 --port 8080
```

## Running Tests

```bash
uv run pytest tests/unit tests/integration submission_frontend/tests -v
```
