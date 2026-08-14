"""
YOLOv5 考试作弊检测系统 - Web 应用
"""
import csv
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_from_directory, send_file, abort
from werkzeug.utils import secure_filename

from config import Config, BASE_DIR
from db_models import db, User, DetectionHistory, SystemLog

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('yolo_app')

# ---------------------------------------------------------------------------
# Flask 应用
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config.from_object(Config)
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH
app.config['SQLALCHEMY_DATABASE_URI'] = Config.SQLALCHEMY_DATABASE_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = Config.SQLALCHEMY_TRACK_MODIFICATIONS
app.secret_key = Config.SECRET_KEY

db.init_app(app)

os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(Config.RESULTS_FOLDER, exist_ok=True)

# 正在运行的检测进程 {detection_id: (process, start_time)}
detection_processes: dict[int, tuple[subprocess.Popen, float]] = {}
_detection_lock = threading.Lock()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def get_train_csv_metrics(metrics_data: dict):
    """读取训练 metrics CSV 文件，返回最后一条记录。"""
    train_folder = Path(Config.TRAIN_FOLDER)
    results_csv = train_folder / 'results.csv'
    if not results_csv.exists():
        return

    with open(results_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return

    # 安全地获取 CSV 列（去掉前后空格匹配）
    last = rows[-1]
    field_map = {k.strip(): k for k in last.keys()}
    def get_val(*names):
        for n in names:
            if n in field_map:
                return last[field_map[n]].strip()
        return 'N/A'

    metrics_data['has_results'] = True
    metrics_data['results'] = {
        'epoch': get_val('epoch'),
        'train_box_loss': get_val('train/box_loss', 'train_box_loss'),
        'train_obj_loss': get_val('train/obj_loss', 'train_obj_loss'),
        'train_cls_loss': get_val('train/cls_loss', 'train_cls_loss'),
        'val_box_loss': get_val('val/box_loss', 'val_box_loss'),
        'val_obj_loss': get_val('val/obj_loss', 'val_obj_loss'),
        'val_cls_loss': get_val('val/cls_loss', 'val_cls_loss'),
        'metrics_precision': get_val('metrics/precision'),
        'metrics_recall': get_val('metrics/recall'),
        'metrics_mAP50': get_val('metrics/mAP_0.5', 'mAP_0.5'),
        'metrics_mAP5095': get_val('metrics/mAP_0.5:0.95', 'mAP_0.5:0.95'),
    }


def find_and_save_result(det_id: int):
    """检测完成后，从 runs/detect 目录查找结果视频，直接通过 /runs/detect/ 路由提供。"""
    runs_dir = Path(Config.RESULTS_FOLDER)
    if not runs_dir.exists():
        logger.error('runs/detect 目录不存在')
        _update_status(det_id, 'error')
        return

    exp_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('exp')],
        key=lambda x: os.path.getmtime(x), reverse=True
    )
    if not exp_dirs:
        logger.info('未找到 exp 输出目录')
        _update_status(det_id, 'completed')
        return

    latest_exp = exp_dirs[0]
    rel_exp = latest_exp.relative_to(runs_dir)  # 例如 'exp' 或 'exp2'
    video_files = list(latest_exp.glob('*.mp4')) + list(latest_exp.glob('*.avi')) + list(latest_exp.glob('*.mov'))

    det = db.session.get(DetectionHistory, det_id)
    if not det:
        return

    if video_files:
        latest_video = max(video_files, key=lambda x: os.path.getmtime(x))
        # 直接使用 /runs/detect/{exp_name}/{filename} 路径，无需复制
        result_path = f'/runs/detect/{rel_exp}/{latest_video.name}'
        det.result_path = result_path
        det.status = 'completed'
        det.progress = 100
        db.session.commit()
        logger.info('检测完成，结果路径: %s', result_path)
    else:
        det.status = 'completed'
        det.progress = 100
        db.session.commit()
        logger.info('检测完成，但 runs/detect 中未找到视频文件')
        logger.info('exp 目录内容: %s', [f.name for f in latest_exp.iterdir()])


def _update_status(det_id: int, status: str):
    det = db.session.get(DetectionHistory, det_id)
    if det:
        det.status = status
        if status in ('completed',):
            det.progress = 100
        db.session.commit()


def _detect_device() -> str:
    """检测是否有 GPU 可用，返回 '0' 或 'cpu'。"""
    try:
        import torch
        if torch.cuda.is_available():
            logger.info('检测到 CUDA GPU: %s', torch.cuda.get_device_name(0))
            return '0'
    except ImportError:
        pass
    logger.info('未检测到 GPU，使用 CPU')
    return 'cpu'


# ---------------------------------------------------------------------------
# 认证路由
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            return jsonify({'success': True, 'redirect': url_for('dashboard')})
        return jsonify({'success': False, 'message': '用户名或密码错误'})
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not username or not password:
            return jsonify({'success': False, 'message': '用户名和密码不能为空'})
        if password != confirm_password:
            return jsonify({'success': False, 'message': '两次密码不一致'})
        if len(password) < 6:
            return jsonify({'success': False, 'message': '密码长度至少6位'})
        if User.query.filter_by(username=username).first():
            return jsonify({'success': False, 'message': '用户名已存在'})

        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        return jsonify({'success': True, 'message': '注册成功，请登录'})
    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# ---------------------------------------------------------------------------
# 页面路由
# ---------------------------------------------------------------------------
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session.get('username'))


@app.route('/video-detection')
def video_detection():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('video_detection.html', username=session.get('username'))


@app.route('/video-detection-v2')
def video_detection_v2():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('video_detection_v2.html', username=session.get('username'))


@app.route('/detection-history')
def detection_history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    detections = DetectionHistory.query.filter_by(user_id=session['user_id']).order_by(
        DetectionHistory.detection_time.desc()).all()
    return render_template('detection_history.html', username=session.get('username'), detections=detections)


@app.route('/model-management')
def model_management():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    models = [
        {'name': 'best.pt', 'description': '考试作弊检测模型 (自定义)', 'size': '14MB', 'speed': '快'},
        {'name': 'yolov5s.pt', 'description': 'COCO预训练模型', 'size': '14MB', 'speed': '快'},
        {'name': 'yolov5m.pt', 'description': '平衡模型 - 速度精度兼顾', 'size': '41MB', 'speed': '中'},
        {'name': 'yolov5l.pt', 'description': '精确模型 - 更高检测精度', 'size': '89MB', 'speed': '慢'},
    ]
    return render_template('model_management.html', username=session.get('username'), models=models)


@app.route('/metrics-display')
def metrics_display():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    metrics_data = {'has_results': False, 'results': {}, 'charts': []}
    get_train_csv_metrics(metrics_data)
    train_folder = Path(Config.TRAIN_FOLDER)
    if train_folder.exists():
        charts = ['F1_curve.png', 'PR_curve.png', 'P_curve.png', 'R_curve.png',
                  'confusion_matrix.png', 'results.png']
        metrics_data['charts'] = [c for c in charts if (train_folder / c).exists()]
    return render_template('metrics_display.html', username=session.get('username'), metrics=metrics_data)


# ---------------------------------------------------------------------------
# 文件服务路由（合并重复路由，防路径穿越）
# ---------------------------------------------------------------------------
@app.route('/uploads/<path:filename>')
def serve_uploaded_video(filename):
    """提供上传目录的文件。"""
    _validate_path_component(filename)
    return send_from_directory(Config.UPLOAD_FOLDER, filename)


@app.route('/runs/detect/<path:subpath>')
def serve_detect_file(subpath):
    """提供 runs/detect 目录下的结果视频。"""
    _validate_path_component(subpath)
    file_path = Path(Config.RESULTS_FOLDER) / subpath
    if not file_path.exists():
        logger.warning('结果文件不存在: %s', file_path)
        abort(404)
    # 明确指定 mimetype 避免 Windows 下的类型识别问题
    if file_path.suffix == '.mp4':
        return send_file(str(file_path), mimetype='video/mp4')
    return send_file(str(file_path))


@app.route('/runs/train/exp/<path:filename>')
def serve_train_image(filename):
    _validate_path_component(filename)
    return send_from_directory(Config.TRAIN_FOLDER, filename)


@app.route('/static/videos/<path:filename>')
def serve_result_video_static(filename):
    _validate_path_component(filename)
    return send_from_directory(BASE_DIR / 'static' / 'videos', filename)


def _validate_path_component(path: str):
    """防止路径穿越 - 拒绝包含 '..' 的路径。"""
    if '..' in path or path.startswith('/'):
        raise PermissionError(f'Invalid path: {path}')


# ---------------------------------------------------------------------------
# 检测核心逻辑
# ---------------------------------------------------------------------------
@app.route('/upload-video', methods=['POST'])
def upload_video():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    if 'video' not in request.files:
        return jsonify({'success': False, 'message': '没有上传文件'})

    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'message': '没有选择文件'})

    if not (file and allowed_file(file.filename)):
        return jsonify({'success': False, 'message': '不支持的文件格式'})

    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    unique_filename = f'{timestamp}_{filename}'
    filepath = os.path.join(Config.UPLOAD_FOLDER, unique_filename)
    file.save(filepath)

    speed_mode = request.form.get('speed_mode', Config.DEFAULT_SPEED_MODE)
    vid_stride = int(request.form.get('vid_stride', Config.DEFAULT_VID_STRIDE))
    confidence = float(request.form.get('confidence', Config.DEFAULT_CONFIDENCE))

    detection = DetectionHistory(
        user_id=session['user_id'],
        filename=filename,
        original_path=filepath,
        model_used=request.form.get('model', 'best.pt'),
        confidence=confidence,
        status='uploaded',
        speed_mode=speed_mode,
        vid_stride=vid_stride,
    )
    db.session.add(detection)
    db.session.commit()

    logger.info('文件上传成功: %s (detection_id=%d)', filename, detection.id)
    return jsonify({'success': True, 'detection_id': detection.id, 'filename': filename})


@app.route('/start-detection/<int:detection_id>', methods=['POST'])
def start_detection(detection_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    with _detection_lock:
        if detection_id in detection_processes:
            return jsonify({'success': False, 'message': '检测已在进行中'})

        detection = db.session.get(DetectionHistory, detection_id)
        if not detection:
            return jsonify({'success': False, 'message': '检测记录不存在'})

        detection.status = 'running'
        db.session.commit()

    thread = threading.Thread(
        target=_run_detection_worker,
        args=(detection_id,),
        daemon=True,
    )
    thread.start()

    return jsonify({'success': True, 'message': '检测已启动'})


def _run_detection_worker(detection_id: int):
    """在后台线程中执行 YOLO 检测（从 start_detection 中提取出来的顶层函数）。"""
    with app.app_context():
        detection = db.session.get(DetectionHistory, detection_id)
        if not detection:
            return

        model_used = detection.model_used
        confidence = detection.confidence
        speed_mode = detection.speed_mode
        vid_stride = detection.vid_stride
        original_path = detection.original_path

        try:
            # 如果选了考试作弊检测模型但没有训练过，自动回退到 yolov5s
            if model_used == 'exam_cheating':
                custom_weights = BASE_DIR / 'runs' / 'train' / 'exp2' / 'weights' / 'best.pt'
                if custom_weights.exists():
                    model_used = str(custom_weights)
                    logger.info('使用自定义考试作弊检测模型')
                else:
                    model_used = 'yolov5s.pt'
                    logger.warning('未找到自定义模型，回退到默认 yolov5s.pt')
            elif model_used == 'best.pt' and not (BASE_DIR / 'best.pt').exists():
                model_used = 'yolov5s.pt'
                logger.warning('best.pt 不存在，回退到 yolov5s.pt')

            logger.info('使用模型: %s', model_used)
            logger.info('置信度: %.2f, 模式: %s, 跳帧: %d', confidence, speed_mode, vid_stride)

            # 根据性能模式选择推理尺寸
            img_size = {'fast': 320, 'balanced': 416, 'quality': 640}.get(speed_mode, 416)

            # 自动检测 GPU
            device_flag = _detect_device()

            detect_script = BASE_DIR / 'detect.py'
            if not detect_script.exists():
                raise FileNotFoundError('detect.py 不存在')

            cmd = [
                sys.executable, str(detect_script),
                '--weights', model_used,
                '--source', original_path,
                '--conf-thres', str(confidence),
                '--img-size', str(img_size),
                '--vid-stride', str(vid_stride),
                '--line-thickness', '2',
                '--device', device_flag,
                '--exist-ok',
                '--name', 'exp',
            ]

            logger.info('执行命令: %s', ' '.join(cmd))

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='ignore',
                bufsize=1,
            )

            with _detection_lock:
                detection_processes[detection_id] = (process, time.time())

            # 读取输出并检查超时
            start_time = time.time()
            timeout = Config.DETECTION_TIMEOUT

            # 匹配 YOLO 进度输出格式: "video 1/1 (123/1000) /path/to/video.mp4: ..."
            progress_pattern = re.compile(r'video\s+\d+/\d+\s+\((\d+)/(\d+)\)')
            # 解析检测统计: " 1 electronic_device, 2 whisperings, 38.8ms"
            stats_pattern = re.compile(r'(\d+)\s+([a-zA-Z_]+)')
            detection_stats = {}

            while True:
                if timeout > 0 and time.time() - start_time > timeout:
                    process.kill()
                    _update_status(detection_id, 'error')
                    logger.error('检测超时（%d秒），已终止', timeout)
                    break

                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line.strip():
                    logger.info('[YOLO] %s', line.strip())

                    # 解析进度
                    progress_m = progress_pattern.search(line)
                    if progress_m:
                        current = int(progress_m.group(1))
                        total = int(progress_m.group(2))
                        if total > 0:
                            pct = min(int(current / total * 100), 99)
                            try:
                                det = db.session.get(DetectionHistory, detection_id)
                                if det and det.progress != pct:
                                    det.progress = pct
                                    db.session.commit()
                            except Exception:
                                pass  # progress 列可能还不存在于旧数据库中

                        # 从检测输出行中解析统计: "1 electronic_device, 2 whisperings"
                        # 只在进度行中解析（排除模型摘要行）
                        for sm in stats_pattern.finditer(line):
                            cls_name = sm.group(2).lower()
                            count = int(sm.group(1))
                            if cls_name != 'no' and count > 0:  # 排除 "(no detections)"
                                # YOLOv5 会对复数加 's', 还原单数形式
                                plural_map = {
                                    'whisperings': 'whispering',
                                    'peekings': 'peeking',
                                    'devices': 'device',
                                    'papers': 'paper',
                                    'elses': 'else',
                                }
                                canonical = plural_map.get(cls_name, cls_name)
                                detection_stats[canonical] = max(
                                    detection_stats.get(canonical, 0), count
                                )

            process.wait()

            if process.returncode == 0:
                # 保存检测统计到数据库
                det = db.session.get(DetectionHistory, detection_id)
                if det and detection_stats:
                    det.stats_json = json.dumps(detection_stats)
                    # 计算总检测数
                    det.total_objects = sum(detection_stats.values())
                    db.session.commit()
                find_and_save_result(detection_id)
            else:
                _update_status(detection_id, 'error')
                logger.error('检测失败，退出码: %d', process.returncode)

        except Exception as e:
            logger.error('检测发生错误: %s', traceback.format_exc())
            _update_status(detection_id, 'error')
        finally:
            with _detection_lock:
                detection_processes.pop(detection_id, None)


@app.route('/stop-detection/<int:detection_id>', methods=['POST'])
def stop_detection(detection_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    with _detection_lock:
        entry = detection_processes.get(detection_id)
        if not entry:
            return jsonify({'success': False, 'message': '没有正在运行的检测'})
        process, _ = entry
        process.kill()
        del detection_processes[detection_id]

    _update_status(detection_id, 'stopped')
    logger.info('检测已手动停止 (detection_id=%d)', detection_id)
    return jsonify({'success': True, 'message': '检测已停止'})


# ---------------------------------------------------------------------------
# 状态查询
# ---------------------------------------------------------------------------
@app.route('/get-logs/<int:detection_id>')
def get_logs(detection_id):
    """获取检测日志（从数据库读取）。"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})
    logs = SystemLog.query.filter_by(detection_id=detection_id).order_by(SystemLog.timestamp.asc()).all()
    return jsonify({
        'success': True,
        'logs': [
            {
                'id': l.id,
                'message': l.message,
                'type': l.log_type,
                'timestamp': l.timestamp.strftime('%H:%M:%S'),
            }
            for l in logs
        ],
    })


@app.route('/get-detection-status/<int:detection_id>')
def get_detection_status(detection_id):
    detection = db.session.get(DetectionHistory, detection_id)
    if not detection:
        return jsonify({'success': False, 'message': '检测不存在'})
    return jsonify({
        'success': True,
        'status': detection.status,
        'result_path': detection.result_path,
        'progress': getattr(detection, 'progress', 0),
    })


@app.route('/result-video/<int:detection_id>')
def result_video(detection_id):
    """通过 detection_id 直接提供检测结果视频，避免路径拼接问题。"""
    detection = db.session.get(DetectionHistory, detection_id)
    if not detection or not detection.result_path:
        logger.warning('检测记录或结果路径不存在 (id=%d)', detection_id)
        abort(404)
    # result_path 格式为 /runs/detect/exp/video.mp4
    relative = detection.result_path.lstrip('/')
    # 去掉 "runs/detect/" 前缀得到 exp/video.mp4
    if relative.startswith('runs/detect/'):
        relative = relative[len('runs/detect/'):]
    file_path = Path(Config.RESULTS_FOLDER) / relative
    if file_path.exists():
        logger.info('提供结果视频: %s', file_path)
        return send_file(str(file_path), mimetype='video/mp4')
    logger.warning('结果视频文件未找到: %s (id=%d)', file_path, detection_id)
    abort(404)


@app.route('/api/debug-result/<int:detection_id>')
def debug_result(detection_id):
    """诊断接口：检查检测结果文件是否存在。"""
    info = {'detection_id': detection_id}
    det = db.session.get(DetectionHistory, detection_id)
    if not det:
        info['error'] = '记录不存在'
        return jsonify(info)
    info['status'] = det.status
    info['result_path'] = det.result_path

    # 检查 runs/detect/ 下的所有 exp 目录
    runs_dir = Path(Config.RESULTS_FOLDER)
    info['runs_dir_exists'] = runs_dir.exists()
    if runs_dir.exists():
        dirs = []
        for d in runs_dir.iterdir():
            if d.is_dir() and d.name.startswith('exp'):
                files = [f.name for f in d.iterdir()] if d.exists() else []
                dirs.append({'name': d.name, 'files': files, 'mtime': str(os.path.getmtime(d))})
        info['exp_dirs'] = sorted(dirs, key=lambda x: x['mtime'], reverse=True)

    # 检查 result_path 对应的文件
    if det.result_path and det.result_path.startswith('/'):
        actual = Path(Config.RESULTS_FOLDER) / det.result_path.replace('/runs/detect/', '', 1)
        info['resolved_path'] = str(actual)
        info['file_exists'] = actual.exists()
        info['file_size'] = actual.stat().st_size if actual.exists() else 0

    logger.info('诊断信息: %s', info)
    return jsonify(info)


@app.route('/detection-stats/<int:detection_id>')
def detection_stats(detection_id):
    """返回检测统计信息。"""
    det = db.session.get(DetectionHistory, detection_id)
    if not det:
        return jsonify({'success': False, 'message': '记录不存在'})
    try:
        stats = json.loads(det.stats_json) if det.stats_json else {}
    except (json.JSONDecodeError, TypeError):
        stats = {}
    return jsonify({'success': True, 'stats': stats, 'total_objects': det.total_objects})


@app.route('/api/running-detections')
def running_detections():
    """返回当前正在运行的检测列表（用于监控页面）。"""
    with _detection_lock:
        running = list(detection_processes.keys())
    return jsonify({'success': True, 'running': running})


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        # 兼容旧数据库：如果缺少 progress 列则添加
        try:
            db.session.execute(db.text('ALTER TABLE detection_history ADD COLUMN progress INTEGER DEFAULT 0'))
            db.session.commit()
            logger.info('已为旧数据库添加 progress 列')
        except Exception:
            pass  # 列已存在或数据库不支持，忽略

        # 兼容旧数据库：如果缺少 stats_json 列则添加
        try:
            db.session.execute(db.text('ALTER TABLE detection_history ADD COLUMN stats_json TEXT DEFAULT \'{}\''))
            db.session.commit()
            logger.info('已为旧数据库添加 stats_json 列')
        except Exception:
            pass

        # 首次启动创建默认管理员
        if not User.query.filter_by(username=Config.ADMIN_USERNAME).first():
            admin = User(username=Config.ADMIN_USERNAME)
            admin.set_password(Config.ADMIN_PASSWORD)
            db.session.add(admin)
            db.session.commit()
            logger.info('已创建默认管理员: %s', Config.ADMIN_USERNAME)

    logger.info('启动 YOLO 检测系统 (debug=%s, port=5000)', Config.DEBUG)
    app.run(debug=Config.DEBUG, host='0.0.0.0', port=5000)
