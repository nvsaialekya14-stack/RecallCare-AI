import os
from flask import Flask
from flask_wtf.csrf import generate_csrf
from config import Config
from extensions import csrf, db, login_manager
from models import CustomerProfile, Notification, User


def create_app(config_class=Config):
    app = Flask(__name__, template_folder='templates', static_folder='static')
    app.config.from_object(config_class)

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['KB_UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['CHROMA_PERSIST_DIR'], exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    from sqlalchemy import event
    from sqlalchemy.engine import Engine
    import sqlite3

    @event.listens_for(Engine, 'connect')
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        if isinstance(dbapi_connection, sqlite3.Connection):
            cursor = dbapi_connection.cursor()
            cursor.execute('PRAGMA journal_mode=WAL;')
            cursor.execute('PRAGMA busy_timeout=30000;')
            cursor.execute('PRAGMA synchronous=NORMAL;')
            cursor.close()

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    from routes.public import public_bp
    from routes.customer import customer_bp
    from routes.assistant import assistant_bp
    from routes.admin_bp import admin_bp

    app.register_blueprint(public_bp)
    app.register_blueprint(customer_bp)
    app.register_blueprint(assistant_bp)
    app.register_blueprint(admin_bp)

    @app.context_processor
    def inject_global_context():
        from flask_login import current_user
        unread_count = 0
        recent_notifs = []
        prof = None
        user_theme = 'dark'

        if current_user.is_authenticated:
            unread_count = Notification.query.filter_by(recipient_id=current_user.id, is_read=False).count()
            recent_notifs = (
                Notification.query.filter_by(recipient_id=current_user.id)
                .order_by(Notification.created_at.desc())
                .limit(6)
                .all()
            )
            prof = CustomerProfile.query.filter_by(user_id=current_user.id).first()
            if prof:
                user_theme = prof.theme_preference

        return {
            'csrf_token_value': generate_csrf(),
            'unread_notifications_count': unread_count,
            'recent_notifications': recent_notifs,
            'customer_profile': prof,
            'user_theme': user_theme,
            'llm_configured': bool(app.config.get('LLM_API_KEY')),
            'hindsight_configured': bool(app.config.get('HINDSIGHT_BASE_URL')),
            'llm_provider': app.config.get('LLM_PROVIDER', 'gemini'),
            'llm_model': app.config.get('LLM_MODEL', 'gemini-2.5-flash'),
            'embedding_model_name': app.config.get('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2'),
        }

    with app.app_context():
        db.create_all()
        try:
            cols = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(conversations)")).fetchall()}
            if 'assistant_mode' not in cols:
                db.session.execute(db.text("ALTER TABLE conversations ADD COLUMN assistant_mode VARCHAR(20) DEFAULT 'support'"))
                db.session.commit()
        except Exception:
            db.session.rollback()

    @app.errorhandler(403)
    def forbidden_error(err):
        from flask import render_template
        return render_template('errors/403.html'), 403

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
