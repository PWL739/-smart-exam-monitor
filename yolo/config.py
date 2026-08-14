"""
集中配置管理 - 所有配置项统一管理，支持环境变量覆盖
"""
import os
from pathlib import Path


BASE_DIR = Path(__file__).parent


class Config:
    """应用配置，所有配置项通过环境变量覆盖"""

    # 密钥 - 必须通过环境变量覆盖
    SECRET_KEY = os.getenv('YOLO_SECRET_KEY', 'change-this-to-a-random-secret-key')

    # 数据库 - 使用相对路径（存入 instance 文件夹，与原始版本一致）
    SQLALCHEMY_DATABASE_URI = os.getenv('YOLO_DATABASE_URL', 'sqlite:///yolo_system.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 文件路径
    UPLOAD_FOLDER = str(BASE_DIR / 'uploads')
    RESULTS_FOLDER = str(BASE_DIR / 'runs' / 'detect')
    TRAIN_FOLDER = str(BASE_DIR / 'runs' / 'train' / 'exp')

    # 上传限制
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

    # 检测默认参数
    DEFAULT_CONFIDENCE = 0.25
    DEFAULT_VID_STRIDE = 2
    DEFAULT_SPEED_MODE = 'balanced'

    # 管理员默认账号（仅首次启动时使用）
    ADMIN_USERNAME = os.getenv('YOLO_ADMIN_USER', 'admin')
    ADMIN_PASSWORD = os.getenv('YOLO_ADMIN_PASSWORD', 'admin123')

    # 开发/生产模式
    DEBUG = os.getenv('YOLO_DEBUG', 'false').lower() == 'true'

    # 检测超时（秒），0 表示不超时
    DETECTION_TIMEOUT = int(os.getenv('YOLO_DETECTION_TIMEOUT', '3600'))
