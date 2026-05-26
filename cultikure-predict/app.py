"""
app.py — CultiKure Flask Application
======================================
Plant-disease detection app with:
  - PostgreSQL via Flask-SQLAlchemy
  - Bcrypt password hashing
  - Real register / login / logout
  - Contact form (saved to DB)
  - Admin dashboard (/admin/messages)
"""

import os
import random
import logging
import json
import urllib.parse
from functools import wraps
from typing import Optional, Union, Tuple, Dict

import requests
import numpy as np
import pandas as pd
from PIL import Image
from flask import (
    Flask, render_template, request, jsonify,
    Response, redirect, url_for, flash, session,
)

try:
    import pillow_avif
except ImportError:
    pass

import torch
import torch.nn as nn
from torchvision import transforms, models

from config import get_config
from models import db, bcrypt, User, ContactMessage
from utils.helpers import (
    allowed_file,
    make_unique_filename,
    cleanup_uploads,
    is_safe_url,
    placeholder_svg,
    cache_key,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App factory ───────────────────────────────────────────────────────────────
cfg = get_config()

app = Flask(
    __name__,
    template_folder=os.path.join(cfg.BASE_DIR, "templates"),
    static_folder=os.path.join(cfg.BASE_DIR, "static"),
)
app.config.from_object(cfg)
app.config["UPLOAD_FOLDER"] = cfg.UPLOAD_FOLDER

os.makedirs(cfg.UPLOAD_FOLDER, exist_ok=True)

# Initialise extensions
db.init_app(app)
bcrypt.init_app(app)

# Create all tables on first run
with app.app_context():
    db.create_all()
    logger.info("Database tables verified / created.")


# ── Session helpers ───────────────────────────────────────────────────────────

def login_user(user: User) -> None:
    """Store the authenticated user's id and admin flag in the session."""
    session["user_id"]  = user.id
    session["username"] = user.username
    session["is_admin"] = user.is_admin


def logout_user() -> None:
    session.clear()


def current_user() -> Optional[User]:
    uid = session.get("user_id")
    if uid is None:
        return None
    return db.session.get(User, uid)


def login_required(f):
    """Decorator — redirects to /login if user is not authenticated."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please log in to access that page.", "error")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """Decorator — 403 if user is not an admin."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("is_admin"):
            flash("Admin access required.", "error")
            return redirect(url_for("home_page"))
        return f(*args, **kwargs)
    return decorated


# ── Load CSV / JSON data ──────────────────────────────────────────────────────

def _load_csv(path: str, label: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path, encoding="cp1252")
        logger.info("Loaded %s (%d rows)", label, len(df))
        return df
    except FileNotFoundError:
        logger.error("CSV not found: %s", path)
    except Exception as exc:
        logger.error("Failed to load %s: %s", label, exc)
    return None


def _load_json(path: str, label: str) -> list:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Loaded %s (%d items)", label, len(data))
        return data
    except FileNotFoundError:
        logger.error("JSON not found: %s", path)
    except Exception as exc:
        logger.error("Failed to load %s: %s", label, exc)
    return []


disease_info    = _load_csv(os.path.join(cfg.DATA_DIR, "disease_info.csv"),    "disease_info")
supplement_info = _load_csv(os.path.join(cfg.DATA_DIR, "supplement_info.csv"), "supplement_info")
market_products = _load_json(os.path.join(cfg.DATA_DIR, "market_products.json"), "market_products")

DATA_OK = disease_info is not None and supplement_info is not None
if not DATA_OK:
    logger.critical("CSV files failed to load — prediction routes will be unavailable.")


# ── ML model ──────────────────────────────────────────────────────────────────
MODEL_READY = False
model       = None


def _load_model():
    if not os.path.exists(cfg.MODEL_PATH):
        logger.error("trained_model.pth not found at %s.", cfg.MODEL_PATH)
        return None, False
    try:
        net = models.resnet50()
        net.fc = nn.Linear(net.fc.in_features, cfg.NUM_CLASSES)
        net.load_state_dict(torch.load(cfg.MODEL_PATH, map_location="cpu"))
        net.eval()
        logger.info("Model loaded from %s", cfg.MODEL_PATH)
        return net, True
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        return None, False


model, MODEL_READY = _load_model()

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def predict(image_path: str) -> Union[Tuple[int, float], Tuple[None, None]]:
    if not MODEL_READY or model is None:
        return None, None
    try:
        img = Image.open(image_path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        tensor = _transform(img).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            probs  = torch.softmax(output, dim=1)
            pred   = int(torch.argmax(probs).item())
            conf   = round(probs[0][pred].item() * 100, 1)
        return pred, conf
    except Exception as exc:
        logger.error("Prediction error for %s: %s", image_path, exc)
        return None, None


# ── Image proxy (unchanged) ───────────────────────────────────────────────────
_IMG_CACHE: Dict[str, Tuple[str, bytes]] = {}
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
]


def _proxied_url(url: str, name: str = "Product") -> str:
    from urllib.parse import quote
    return f"/img_proxy?url={quote(str(url), safe='')}&label={quote(str(name), safe='')}"


def _safe_row(df: pd.DataFrame, idx: int) -> Optional[pd.Series]:
    if df is None or idx < 0 or idx >= len(df):
        return None
    return df.iloc[idx]


# ── Routes — Public ───────────────────────────────────────────────────────────

@app.route("/")
def home_page():
    return render_template("home.html", user=current_user())


@app.route("/index")
def ai_engine_page():
    return render_template("index.html", model_ready=MODEL_READY, user=current_user())


# ── Register ──────────────────────────────────────────────────────────────────

@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("home_page"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email",    "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        # ── Validation ────────────────────────────────────────────────────────
        if not username or not email or not password:
            flash("All fields are required.", "error")
            return render_template("register.html", username=username, email=email)

        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html", username=username, email=email)

        if len(password) < 8:
            flash("Password must be at least 8 characters.", "error")
            return render_template("register.html", username=username, email=email)

        if User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "error")
            return render_template("register.html", username=username, email=email)

        if User.query.filter_by(username=username).first():
            flash("That username is already taken.", "error")
            return render_template("register.html", username=username, email=email)

        # ── Create user ───────────────────────────────────────────────────────
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        logger.info("New user registered: %s <%s>", username, email)
        flash("Account created! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


# ── Login ─────────────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("home_page"))

    if request.method == "POST":
        email    = request.form.get("email",    "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter your email and password.", "error")
            return render_template("login.html", email=email)

        user = User.query.filter_by(email=email).first()

        if user is None or not user.check_password(password):
            flash("Invalid email or password.", "error")
            return render_template("login.html", email=email)

        login_user(user)
        logger.info("User logged in: %s <%s>", user.username, user.email)
        flash(f"Welcome back, {user.username}!", "success")
        return redirect(url_for("ai_engine_page"))

    return render_template("login.html")


# ── Logout ────────────────────────────────────────────────────────────────────

@app.route("/logout")
@login_required
def logout():
    username = session.get("username", "User")
    logout_user()
    flash(f"Goodbye, {username}! You have been logged out.", "success")
    return redirect(url_for("home_page"))


# ── Contact form ──────────────────────────────────────────────────────────────

@app.route("/contact", methods=["GET", "POST"])
def contact():
    user = current_user()

    if request.method == "POST":
        name    = request.form.get("name",    "").strip()
        email   = request.form.get("email",   "").strip().lower()
        subject = request.form.get("subject", "").strip()
        message = request.form.get("message", "").strip()

        # ── Validation ────────────────────────────────────────────────────────
        if not name or not email or not subject or not message:
            flash("All fields are required.", "error")
            return render_template("contact-us.html", user=user,
                                   name=name, email=email,
                                   subject=subject, message=message)

        if len(message) < 10:
            flash("Message is too short. Please provide more detail.", "error")
            return render_template("contact-us.html", user=user,
                                   name=name, email=email,
                                   subject=subject, message=message)

        # ── Save to DB ────────────────────────────────────────────────────────
        msg = ContactMessage(
            name    = name,
            email   = email,
            subject = subject,
            message = message,
            user_id = user.id if user else None,
        )
        db.session.add(msg)
        db.session.commit()

        logger.info("Contact message saved from %s <%s>", name, email)
        flash("Your message has been sent! We'll get back to you soon.", "success")
        return redirect(url_for("contact"))

    return render_template("contact-us.html", user=user)


# ── Admin dashboard — view all messages ───────────────────────────────────────

@app.route("/admin/messages")
@login_required
@admin_required
def admin_messages():
    """Admin-only: list all contact messages, newest first."""
    contact_messages = ContactMessage.query.order_by(ContactMessage.sent_at.desc()).all()
    unread           = ContactMessage.query.filter_by(is_read=False).count()
    return render_template(
        "admin/messages.html",
        contact_messages=contact_messages,
        unread=unread,
        user=current_user(),
    )


@app.route("/admin/messages/<int:msg_id>/read", methods=["POST"])
@login_required
@admin_required
def admin_mark_read(msg_id: int):
    """Mark a message as read."""
    msg = db.session.get(ContactMessage, msg_id)
    if msg:
        msg.is_read = True
        db.session.commit()
    return redirect(url_for("admin_messages"))


@app.route("/admin/messages/<int:msg_id>/delete", methods=["POST"])
@login_required
@admin_required
def admin_delete_message(msg_id: int):
    """Delete a message."""
    msg = db.session.get(ContactMessage, msg_id)
    if msg:
        db.session.delete(msg)
        db.session.commit()
        flash("Message deleted.", "success")
    return redirect(url_for("admin_messages"))


# ── Search disease (unchanged) ────────────────────────────────────────────────

@app.route("/search_disease")
def search_disease():
    if not DATA_OK:
        return jsonify({"error": "Data unavailable"}), 503

    query = request.args.get("q", "").strip().lower()
    if not query:
        return jsonify([])

    results = []
    for _, row in disease_info.iterrows():
        disease_name = str(row.get("disease_name", ""))
        if query not in disease_name.lower():
            continue

        matched_prod = None
        for prod in market_products:
            if prod.get("fruit", "").lower() in disease_name.lower():
                matched_prod = prod
                break

        if matched_prod:
            sname = matched_prod.get("name", "Product")
            simage = (matched_prod["image_url"]
                      if matched_prod.get("image_url")
                      else "/static/images/supplements/default_product.png")
            if matched_prod.get("buy_link"):
                buy_link = matched_prod["buy_link"]
            else:
                search_term = matched_prod.get("search_term", sname)
                buy_link = f"https://www.amazon.in/s?k={urllib.parse.quote(search_term)}"
        else:
            s_idx = disease_info.index[disease_info["disease_name"] == disease_name].tolist()
            s_row = _safe_row(supplement_info, s_idx[0] if s_idx else -1)
            sname    = s_row.get("supplement name", "N/A") if s_row is not None else "N/A"
            raw_img  = s_row.get("supplement image", "") if s_row is not None else ""
            simage   = _proxied_url(raw_img, sname)
            buy_link = s_row.get("buy link", "#") if s_row is not None else "#"

        results.append({
            "disease_name":    disease_name,
            "description":     row.get("description", ""),
            "supplement_name": sname,
            "supplement_image": simage,
            "buy_link":        buy_link,
        })

    return jsonify(results)


# ── Market (unchanged) ────────────────────────────────────────────────────────

@app.route("/market")
def market():
    if not market_products:
        flash("Marketplace data is currently unavailable.", "error")
        return render_template("market.html", unique_fruits=[], supplement_name=[])

    unique_fruits    = sorted(set(p["fruit"] for p in market_products))
    supplement_name  = []
    disease          = []
    buy              = []
    supplement_image = []
    fruit_list       = []
    product_type     = []

    for prod in market_products:
        fruit_list.append(prod.get("fruit", "Unknown"))
        supplement_name.append(prod.get("name", "Product"))
        disease.append(prod.get("disease", "General use"))
        p_type = prod.get("type", "supplement")
        product_type.append(p_type)

        if prod.get("buy_link"):
            buy.append(prod["buy_link"])
        else:
            q = urllib.parse.quote(prod.get("search_term", prod.get("name", "")))
            buy.append(f"https://www.amazon.in/s?k={q}")

        if prod.get("image_url"):
            supplement_image.append(prod["image_url"])
        else:
            fname = prod.get("fruit", "default").lower().replace(" ", "_")
            supplement_image.append(f"/static/images/supplements/{fname}_{p_type}.jpg")

    return render_template(
        "market.html",
        unique_fruits=unique_fruits,
        fruit_list=fruit_list,
        product_type=product_type,
        supplement_name=supplement_name,
        disease=disease,
        buy=buy,
        supplement_image=supplement_image,
    )


# ── Image proxy (unchanged) ───────────────────────────────────────────────────

@app.route("/img_proxy")
def img_proxy():
    url   = request.args.get("url",   "").strip()
    label = request.args.get("label", "Product")

    if not is_safe_url(url):
        return Response(placeholder_svg(label), content_type="image/svg+xml",
                        headers={"Cache-Control": "public, max-age=3600"})

    key = cache_key(url)
    if key in _IMG_CACHE:
        ct, data = _IMG_CACHE[key]
        return Response(data, content_type=ct,
                        headers={"Cache-Control": "public, max-age=86400"})

    if len(_IMG_CACHE) >= cfg.PROXY_MAX_CACHE:
        _IMG_CACHE.clear()

    try:
        from urllib.parse import urlparse
        parsed  = urlparse(url)
        origin  = f"{parsed.scheme}://{parsed.netloc}"
        headers = {
            "User-Agent":     random.choice(_USER_AGENTS),
            "Accept":         "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            "Accept-Language":"en-IN,en;q=0.9",
            "Referer":        origin + "/",
            "Origin":         origin,
            "Sec-Fetch-Dest": "image",
            "Sec-Fetch-Mode": "no-cors",
            "Sec-Fetch-Site": "same-origin",
        }
        resp = requests.get(url, headers=headers, timeout=cfg.PROXY_TIMEOUT,
                            allow_redirects=True, stream=False)
        ct = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
        if resp.status_code == 200 and ct.startswith("image/") and len(resp.content) > 500:
            _IMG_CACHE[key] = (ct, resp.content)
            return Response(resp.content, content_type=ct,
                            headers={"Cache-Control": "public, max-age=86400"})
    except requests.exceptions.Timeout:
        logger.warning("img_proxy: timeout %s", url[:80])
    except requests.exceptions.RequestException as exc:
        logger.warning("img_proxy: error %s — %s", url[:80], exc)
    except Exception as exc:
        logger.error("img_proxy: unexpected — %s", exc)

    svg = placeholder_svg(label)
    _IMG_CACHE[key] = ("image/svg+xml", svg)
    return Response(svg, content_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=3600"})


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def page_not_found(exc):
    return render_template("404.html"), 404

@app.errorhandler(500)
def internal_server_error(exc):
    logger.exception("500 on %s", request.path)
    return render_template("500.html"), 500

@app.errorhandler(413)
def request_entity_too_large(exc):
    flash("File too large. Maximum upload size is 10 MB.", "error")
    return redirect(url_for("ai_engine_page"))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    logger.info("Starting CultiKure on port %d (debug=%s)", port, cfg.DEBUG)
    app.run(host="0.0.0.0", port=port, debug=cfg.DEBUG)
