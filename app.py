from __future__ import annotations

import os
from functools import wraps
from pathlib import Path

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, session, url_for

from utils.auth import AuthManager
from utils.database import DatabaseManager
from utils.expensetracker import ExpenseTracker
from utils.synbot import FinanceSynBot
from utils.data_loader import load_csv_data


BASE_DIR = Path(__file__).resolve().parent
DB_NAME = BASE_DIR / "expenses.db"
CATEGORIES = [
    "Food",
    "Transport",
    "Bills",
    "Shopping",
    "Health",
    "Education",
    "Rent",
    "Salary",
    "Freelance",
    "Investment",
    "Insurance",
    "Entertainment",
    "Travel",
    "Other",
]
GOAL_CATEGORIES = [
    "Emergency Fund",
    "Travel",
    "Education",
    "Gadget",
    "Home",
    "Vehicle",
    "Investment",
    "Lifestyle",
]

app = Flask(__name__)
app.secret_key = os.environ.get("FUTURE_FUND_SECRET", "future-fund-dev-secret")

auth_manager = AuthManager(DB_NAME)
tracker = ExpenseTracker(DB_NAME)
db_manager = DatabaseManager(DB_NAME)
bot = FinanceSynBot(DB_NAME)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_email" not in session:
            flash("Please login to continue.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def format_currency(value: float) -> str:
    return f"Rs. {float(value):,.2f}"


def build_goal_snapshots(user_email: str) -> pd.DataFrame:
    goals_df = db_manager.fetch_goals(user_email)
    if goals_df.empty:
        return goals_df

    goals_df = goals_df.copy()
    goals_df["deadline"] = pd.to_datetime(goals_df["deadline"], errors="coerce")
    goals_df["created_at"] = pd.to_datetime(goals_df["created_at"], errors="coerce")
    goals_df["progress_ratio"] = (
        goals_df["current_amount"] / goals_df["target_amount"].replace(0, pd.NA)
    ).fillna(0.0).clip(lower=0, upper=1)
    goals_df["remaining_amount"] = (
        goals_df["target_amount"] - goals_df["current_amount"]
    ).clip(lower=0.0)
    goals_df["days_left"] = (
        goals_df["deadline"] - pd.Timestamp.today().normalize()
    ).dt.days
    goals_df["days_left"] = goals_df["days_left"].where(
        goals_df["deadline"].notna(), other=pd.NA
    )

    def monthly_target(row: pd.Series) -> float:
        if pd.isna(row["days_left"]) or row["days_left"] <= 0:
            return float(row["remaining_amount"])
        months_left = max(float(row["days_left"]) / 30.0, 1.0)
        return float(row["remaining_amount"]) / months_left

    def status_label(row: pd.Series) -> str:
        if row["progress_ratio"] >= 1:
            return "Completed"
        if pd.notna(row["days_left"]) and row["days_left"] < 0:
            return "Overdue"
        if row["progress_ratio"] >= 0.65:
            return "On Track"
        if row["progress_ratio"] >= 0.35:
            return "Needs Focus"
        return "At Risk"

    goals_df["monthly_target"] = goals_df.apply(monthly_target, axis=1)
    goals_df["status_label"] = goals_df.apply(status_label, axis=1)
    goals_df["progress_percent"] = (goals_df["progress_ratio"] * 100).round(1)
    return goals_df.sort_values(["progress_ratio", "created_at"], ascending=[False, False])


def get_goal_detail_context(user_email: str, goal_name: str | None) -> dict:
    goals_df = build_goal_snapshots(user_email)
    if goals_df.empty:
        return {
            "goals": goals_df.to_dict("records"),
            "goal_options": [],
            "selected_goal": None,
            "related_transactions": [],
        }

    selected_name = goal_name or goals_df.iloc[0]["goal_name"]
    selected_rows = goals_df.loc[goals_df["goal_name"] == selected_name]
    if selected_rows.empty:
        selected_rows = goals_df.head(1)
        selected_name = str(selected_rows.iloc[0]["goal_name"])

    selected_goal = selected_rows.iloc[0].to_dict()
    selected_goal["deadline_display"] = (
        selected_goal["deadline"].date().isoformat()
        if pd.notna(selected_goal["deadline"])
        else "Not Set"
    )
    selected_goal["created_at_display"] = (
        selected_goal["created_at"].date().isoformat()
        if pd.notna(selected_goal["created_at"])
        else "Recently"
    )
    # Enhanced ML Risk Analysis
    selected_goal["analysis"] = tracker.get_goal_analysis(
        user_email,
        selected_name,
        float(selected_goal["target_amount"]),
        float(selected_goal["current_amount"]),
        selected_goal["deadline"].date().isoformat() if pd.notna(selected_goal["deadline"]) else None
    )

    transactions_df = tracker.fetch_transactions(user_email)
    if transactions_df.empty:
        related = transactions_df
    else:
        related = transactions_df[
            transactions_df["title"].str.contains(selected_name, case=False, na=False) |
            transactions_df["description"].str.contains(selected_name, case=False, na=False)
        ]
    return {
        "goals": goals_df.to_dict("records"),
        "goal_options": goals_df["goal_name"].tolist(),
        "selected_goal": selected_goal,
        "related_transactions": related.to_dict("records") if not related.empty else [],
    }


@app.route("/")
def landing():
    """Cinematic Landing Page Entry Point"""
    return render_template("landing.html")


@app.context_processor
def inject_globals():
    return {
        "nav_items": [
            {"endpoint": "dashboard", "label": "Home", "icon": "🏠"},
            {"endpoint": "goal_details", "label": "Goals", "icon": "🎯"},
            {"endpoint": "analytics", "label": "Stats", "icon": "📈"},
            {"endpoint": "transactions", "label": "Log Book", "icon": "📜"},
            {"endpoint": "add_transaction", "label": "Add Record", "icon": "➕"},
            {"endpoint": "create_goal", "label": "New Goal", "icon": "✨"},
            {"endpoint": "ai_advisor", "label": "AI Advisor", "icon": "🤖"},
        ],
        "current_user_name": session.get("user_name", ""),
        "current_user_email": session.get("user_email", ""),
        "format_currency": format_currency,
    }



@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        success, message, user = auth_manager.login_user(email, password)
        if success and user:
            session["logged_in"] = True
            session["user_email"] = user["email"]
            session["user_name"] = user["name"]
            flash(message, "success")
            return redirect(url_for("dashboard"))
        flash(message, "error")
    return render_template("login.html", auth_mode=True)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "")
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        success, message = auth_manager.register_user(name, email, password)
        if success:
            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("login"))
        flash(message, "error")
    return render_template("register.html", auth_mode=True)


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    user_email = session["user_email"]
    user_totals = tracker.calculate_totals(user_email)
    totals = {
        "income": user_totals.get("income_total", 0),
        "expense": user_totals.get("expense_total", 0),
        "net_savings": user_totals.get("net_savings", 0),
        "count": user_totals.get("transaction_count", 0)
    }
    monthly_summary = tracker.monthly_summary(user_email)
    latest_transactions = tracker.fetch_transactions(user_email).head(8)
    goals_df = build_goal_snapshots(user_email)
    insights = tracker.get_ml_insights(user_email)

    monthly_labels = monthly_summary["month"].tolist() if not monthly_summary.empty else []
    monthly_income = monthly_summary["income"].round(2).tolist() if not monthly_summary.empty else []
    monthly_expense = monthly_summary["expense"].round(2).tolist() if not monthly_summary.empty else []
    monthly_savings = monthly_summary["net_savings"].round(2).tolist() if not monthly_summary.empty else []

    latest_transactions = latest_transactions.copy()
    if not latest_transactions.empty:
        latest_transactions["transaction_date"] = pd.to_datetime(
            latest_transactions["transaction_date"], errors="coerce"
        ).dt.date

    # Convert insights dict to list for template compatibility
    insight_list = []
    if insights:
        if insights.get("spending_pattern") != "No data":
            insight_list.append(f"<b>Pattern:</b> {insights.get('spending_pattern')}")
            insight_list.append(f"<b>Top Category:</b> {insights.get('highest_spending_category')}")
            insight_list.append(f"<b>Forecast:</b> Rs. {insights.get('predicted_next_expense')}")
        insight_list.append(insights.get("message", ""))

    return render_template(
        "dashboard.html",
        totals=totals,
        insights=insight_list,
        goals=goals_df.to_dict("records") if not goals_df.empty else [],
        latest_transactions=latest_transactions.to_dict("records") if not latest_transactions.empty else [],
        monthly_labels=monthly_labels,
        monthly_income=monthly_income,
        monthly_expense=monthly_expense,
        monthly_savings=monthly_savings,
    )


@app.route("/create-goal", methods=["GET", "POST"])
@login_required
def create_goal():
    preview = None
    if request.method == "POST":
        goal_name = request.form.get("goal_name", "").strip()
        target_amount = float(request.form.get("target_amount", 0) or 0)
        current_amount = float(request.form.get("current_amount", 0) or 0)
        deadline = request.form.get("deadline", "")
        category = request.form.get("goal_category", "")
        preview = {
            "goal_name": goal_name,
            "target_amount": target_amount,
            "current_amount": current_amount,
            "deadline": deadline,
            "goal_category": category,
        }

        if not goal_name:
            flash("Please enter a goal name.", "error")
        elif target_amount <= 0:
            flash("Target amount must be greater than 0.", "error")
        elif current_amount > target_amount:
            flash("Current amount cannot be greater than target amount.", "error")
        else:
            db_manager.upsert_goal(
                session["user_email"],
                goal_name,
                target_amount,
                current_amount=current_amount,
                deadline=deadline or None,
            )
            flash("Goal saved successfully.", "success")
            return redirect(url_for("goal_details", goal=goal_name))

    return render_template(
        "create_goal.html",
        goal_categories=GOAL_CATEGORIES,
        preview=preview,
    )


@app.route("/goal-details")
@login_required
def goal_details():
    selected_goal_name = request.args.get("goal", "")
    context = get_goal_detail_context(session["user_email"], selected_goal_name)
    return render_template("goal_details.html", **context)


@app.route("/add-transaction", methods=["GET", "POST"])
@login_required
def add_transaction():
    goals_df = build_goal_snapshots(session["user_email"])
    goal_names = goals_df["goal_name"].tolist() if not goals_df.empty else []

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        amount = float(request.form.get("amount", 0) or 0)
        transaction_type = request.form.get("transaction_type", "expense")
        category = request.form.get("category", "Other")
        transaction_date = request.form.get("transaction_date", "")
        linked_goal = request.form.get("linked_goal", "")
        description = request.form.get("description", "").strip()

        if linked_goal:
            description = f"[Goal: {linked_goal}] {description}".strip()

        if not title:
            flash("Please enter a transaction title.", "error")
        elif amount <= 0:
            flash("Amount must be greater than 0.", "error")
        else:
            tracker.add_transaction(
                user_email=session["user_email"],
                transaction_date=transaction_date,
                title=title,
                amount=amount,
                transaction_type=transaction_type,
                category=category,
                description=description,
            )
            flash("Transaction saved successfully.", "success")
            return redirect(url_for("transactions"))

    return render_template(
        "add_transaction.html",
        categories=CATEGORIES,
        goal_names=goal_names,
    )


@app.route("/transactions", methods=["GET", "POST"])
@login_required
def transactions():
    if request.method == "POST":
        transaction_id = int(request.form.get("transaction_id", 0) or 0)
        if transaction_id:
            deleted = db_manager.delete_transaction(transaction_id, session["user_email"])
            flash(
                "Transaction deleted successfully." if deleted else "Unable to delete the selected transaction.",
                "success" if deleted else "error",
            )
        return redirect(url_for("transactions"))

    query = request.args.get("query", "").strip()
    selected_type = request.args.get("type", "all")
    selected_category = request.args.get("category", "All")

    transactions_df = tracker.fetch_transactions(
        session["user_email"],
        transaction_type=selected_type,
        category=selected_category,
    )
    if query:
        transactions_df = transactions_df[
            transactions_df["title"].str.contains(query, case=False, na=False)
        ]

    type_options = ["all"]
    category_options = ["All"]
    all_transactions = tracker.fetch_transactions(session["user_email"])
    if not all_transactions.empty:
        type_options += sorted(all_transactions["type"].dropna().unique().tolist())
        category_options += sorted(all_transactions["category"].dropna().unique().tolist())

    visible_income = (
        float(transactions_df.loc[transactions_df["type"] == "income", "amount"].sum())
        if not transactions_df.empty
        else 0.0
    )
    visible_expense = (
        float(transactions_df.loc[transactions_df["type"] == "expense", "amount"].sum())
        if not transactions_df.empty
        else 0.0
    )

    if not transactions_df.empty:
        transactions_df = transactions_df.copy()
        transactions_df["transaction_date"] = pd.to_datetime(
            transactions_df["transaction_date"], errors="coerce"
        ).dt.date

    return render_template(
        "transactions.html",
        transactions=transactions_df.to_dict("records") if not transactions_df.empty else [],
        type_options=type_options,
        category_options=category_options,
        selected_type=selected_type,
        selected_category=selected_category,
        query=query,
        visible_income=visible_income,
        visible_expense=visible_expense,
    )


@app.route("/analytics")
@login_required
def analytics():
    user_email = session["user_email"]
    transactions_df = tracker.fetch_transactions(user_email)
    user_totals = tracker.calculate_totals(user_email)
    totals = {
        "income": user_totals.get("income_total", 0),
        "expense": user_totals.get("expense_total", 0),
        "net_savings": user_totals.get("net_savings", 0),
    }
    monthly_df = tracker.monthly_summary(user_email)
    insights = tracker.get_ml_insights(user_email)

    expense_summary = tracker.category_summary(user_email, "expense")
    income_summary = tracker.category_summary(user_email, "income")

    # Convert insights dict to list for template compatibility
    insight_list = []
    if insights:
        if insights.get("spending_pattern") != "No data":
            insight_list.append(f"Spending Pattern: {insights.get('spending_pattern')}")
            insight_list.append(f"Highest Spending Category: {insights.get('highest_spending_category')}")
            insight_list.append(f"Predicted Next Month Expense: Rs. {insights.get('predicted_next_expense')}")
        insight_list.append(insights.get("message", ""))

    return render_template(
        "analytics.html",
        totals=totals,
        insights=insight_list,
        expense_labels=expense_summary["category"].tolist() if not expense_summary.empty else [],
        expense_values=expense_summary["amount"].round(2).tolist() if not expense_summary.empty else [],
        income_labels=income_summary["category"].tolist() if not income_summary.empty else [],
        income_values=income_summary["amount"].round(2).tolist() if not income_summary.empty else [],
        monthly_labels=monthly_df["month"].tolist() if not monthly_df.empty else [],
        monthly_income=monthly_df["income"].round(2).tolist() if not monthly_df.empty else [],
        monthly_expense=monthly_df["expense"].round(2).tolist() if not monthly_df.empty else [],
        monthly_savings=monthly_df["net_savings"].round(2).tolist() if not monthly_df.empty else [],
        transaction_count=len(transactions_df),
    )


@app.route("/ai-advisor/clear", methods=["POST"])
@login_required
def clear_chat():
    session["chat_history"] = []
    flash("Conversation history cleared.", "success")
    return redirect(url_for("ai_advisor"))


@app.route("/ai-advisor/delete/<int:index>", methods=["POST"])
@login_required
def delete_chat_item(index):
    history = session.get("chat_history", [])
    if 0 <= index < len(history):
        del history[index]
        session["chat_history"] = history
        session.modified = True
        flash("Message pair deleted.", "success")
    return redirect(url_for("ai_advisor"))


@app.route("/ai-advisor", methods=["GET", "POST"])
@login_required
def ai_advisor():
    chat_history = session.setdefault("chat_history", [])
    transactions_df = tracker.fetch_transactions(session["user_email"])
    if request.method == "POST":
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            flash("Please enter a finance question first.", "error")
        else:
            answer = bot.get_budget_insights(
                prompt,
                session["user_email"],
                transactions_df,
            )
            chat_history.insert(0, {"question": prompt, "answer": answer})
            session["chat_history"] = chat_history[:10]
            session.modified = True
            return redirect(url_for("ai_advisor"))

    return render_template(
        "ai_advisor.html",
        suggested_prompts=[
            "How can I improve my savings this month?",
            "What is my highest spending category?",
            "Predict my next month expense.",
            "Give me a budget summary.",
        ],
        chat_history=chat_history,
    )


if __name__ == "__main__":
    # Goal Guard Auto-Seed System
    try:
        default_email = "admin@futurefund.com"
        
        # 1. Always ensure admin user exists
        if not auth_manager.user_exists(default_email):
            print("Goal Guard: Initializing default wealth account...")
            auth_manager.register_user("Wealth Strategist", default_email, "admin1234")
            
        # 2. Synchronize data for admin account
        load_csv_data(db_manager, tracker, default_email)
        print(f"Goal Guard: Wealth intelligence ready for {default_email}.")
        
    except Exception as startup_err:
        print(f"Goal Guard Warning (Startup): Configuration check failed. {startup_err}")

    app.run(debug=True, port=5000)
