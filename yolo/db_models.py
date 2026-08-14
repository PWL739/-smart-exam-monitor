"""
数据库模型 - 用户、检测历史、系统日志
"""
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = 'user'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)
    detections = db.relationship('DetectionHistory', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'


class DetectionHistory(db.Model):
    __tablename__ = 'detection_history'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(200), nullable=False)
    original_path = db.Column(db.String(500))
    result_path = db.Column(db.String(500))
    model_used = db.Column(db.String(100))
    confidence = db.Column(db.Float, default=0.25)
    speed_mode = db.Column(db.String(50), default='balanced')
    vid_stride = db.Column(db.Integer, default=2)
    detection_time = db.Column(db.DateTime, default=datetime.now)
    status = db.Column(db.String(50), default='pending')
    total_objects = db.Column(db.Integer, default=0)
    progress = db.Column(db.Integer, default=0)  # 检测进度百分比 0-100
    stats_json = db.Column(db.Text, default='{}')  # 检测统计 JSON {"class": count}

    def __repr__(self):
        return f'<DetectionHistory {self.id}: {self.filename} ({self.status})>'


class SystemLog(db.Model):
    __tablename__ = 'system_log'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    detection_id = db.Column(db.Integer, db.ForeignKey('detection_history.id'), nullable=True)
    message = db.Column(db.String(500), nullable=False)
    log_type = db.Column(db.String(20), default='info')
    timestamp = db.Column(db.DateTime, default=datetime.now)

    def __repr__(self):
        return f'<SystemLog {self.id}: {self.log_type} - {self.message[:50]}>'
