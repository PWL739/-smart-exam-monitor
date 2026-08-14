from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import sys
import subprocess
import threading
from datetime import datetime
from pathlib import Path
import csv
import json

app = Flask(__name__)
app.config['SECRET_KEY'] = 'yolo_detection_secret_key_2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///yolo_system.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'runs/detect'
app.config['TRAIN_FOLDER'] = 'runs/train/exp'
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# 数据集配置与训练好的考试作弊检测模型
app.config['DATA_YAML'] = 'data/exam_cheating.yaml'
app.config['DEFAULT_WEIGHTS'] = 'runs/train/weights/best.pt'

# 6 个考试作弊行为类别：英文类名 -> 中文名 + 风险等级
CLASS_META = {
    'electronic_device': {'cn': '电子设备', 'risk': 'high'},
    'paper_documents':   {'cn': '纸质资料', 'risk': 'high'},
    'peeking':           {'cn': '偷看他人', 'risk': 'medium'},
    'else':              {'cn': '其他异常', 'risk': 'low'},
    'whispering':        {'cn': '交头接耳', 'risk': 'medium'},
    'special_signal':    {'cn': '特殊手势', 'risk': 'high'},
}
CLASS_ORDER = list(CLASS_META.keys())

db = SQLAlchemy(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)


def resolve_weights(model_used):
    """把前端传来的模型名解析为真实权重路径。
    优先使用训练好的考试作弊检测模型 best.pt。"""
    if not model_used or model_used in ('best.pt', 'best', 'trained', 'exam'):
        if Path(app.config['DEFAULT_WEIGHTS']).exists():
            return app.config['DEFAULT_WEIGHTS']
    # 用户显式选择了官方 yolov5 系列模型
    if Path(model_used).exists():
        return model_used
    # 回退：训练模型存在就用它，否则用所选/默认
    if Path(app.config['DEFAULT_WEIGHTS']).exists():
        return app.config['DEFAULT_WEIGHTS']
    return model_used


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)
    detections = db.relationship('DetectionHistory', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(200), nullable=False)
    original_path = db.Column(db.String(500))
    result_path = db.Column(db.String(500))
    model_used = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    speed_mode = db.Column(db.String(50), default='balanced')
    vid_stride = db.Column(db.Integer, default=2)
    detection_time = db.Column(db.DateTime, default=datetime.now)
    status = db.Column(db.String(50), default='pending')
    total_objects = db.Column(db.Integer, default=0)
    result_summary = db.Column(db.Text)  # JSON: 每个类别的检测统计


class SystemLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    detection_id = db.Column(db.Integer, db.ForeignKey('detection_history.id'))
    message = db.Column(db.String(500), nullable=False)
    log_type = db.Column(db.String(20), default='info')
    timestamp = db.Column(db.DateTime, default=datetime.now)


detection_processes = {}


def add_log(user_id, detection_id, message, log_type='info'):
    with app.app_context():
        log = SystemLog(
            user_id=user_id,
            detection_id=detection_id,
            message=message,
            log_type=log_type
        )
        db.session.add(log)
        db.session.commit()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def ensure_schema():
    """轻量级迁移：为旧数据库补齐缺失的列，避免删库丢历史。"""
    from sqlalchemy import text
    with db.engine.connect() as conn:
        cols = [r[1] for r in conn.execute(text("PRAGMA table_info(detection_history)"))]
        if 'result_summary' not in cols:
            conn.execute(text("ALTER TABLE detection_history ADD COLUMN result_summary TEXT"))
            conn.commit()


def transcode_to_h264(src_path):
    """把 YOLO 输出的 mp4v 视频转码为浏览器可直接播放的 H.264 (avc1)。
    返回新文件路径；失败则返回原路径。"""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return src_path

    src = Path(src_path)
    dst = src.with_name(src.stem + '_web.mp4')
    cmd = [
        ffmpeg, '-y', '-i', str(src),
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        '-an', str(dst)
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return str(dst)
    except Exception:
        pass
    return src_path


def load_class_names():
    """从 exam_cheating.yaml 读取类别名顺序（与训练一致）。"""
    try:
        import yaml
        with open(app.config['DATA_YAML'], 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        names = data.get('names')
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            return names
    except Exception:
        pass
    return CLASS_ORDER


def aggregate_labels(labels_dir):
    """汇总 detect.py 生成的 *.txt 标签文件，得到每类检测统计。"""
    names = load_class_names()
    counts = {}          # class_idx -> 检测框总数
    frames = {}          # class_idx -> 出现的帧数
    max_conf = {}        # class_idx -> 最高置信度
    total = 0
    labels_dir = Path(labels_dir)
    if labels_dir.exists():
        for txt in labels_dir.glob('*.txt'):
            seen = set()
            try:
                with open(txt, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.split()
                        if not parts:
                            continue
                        cid = int(float(parts[0]))
                        conf = float(parts[5]) if len(parts) >= 6 else 0.0
                        counts[cid] = counts.get(cid, 0) + 1
                        max_conf[cid] = max(max_conf.get(cid, 0.0), conf)
                        seen.add(cid)
                        total += 1
                for cid in seen:
                    frames[cid] = frames.get(cid, 0) + 1
            except Exception:
                continue

    risk_weight = {'high': 3, 'medium': 2, 'low': 1}
    items = []
    risk_score = 0
    for cid, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        en = names[cid] if cid < len(names) else f'class_{cid}'
        meta = CLASS_META.get(en, {'cn': en, 'risk': 'low'})
        items.append({
            'class_id': cid,
            'name_en': en,
            'name_cn': meta['cn'],
            'risk': meta['risk'],
            'count': cnt,
            'frames': frames.get(cid, 0),
            'max_conf': round(max_conf.get(cid, 0.0), 3),
        })
        risk_score += cnt * risk_weight.get(meta['risk'], 1)

    if risk_score == 0:
        level = 'none'
    elif risk_score < 30:
        level = 'low'
    elif risk_score < 100:
        level = 'medium'
    else:
        level = 'high'

    return {
        'total_objects': total,
        'classes': items,
        'risk_level': level,
        'risk_score': risk_score,
    }


@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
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
        username = request.form.get('username')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            return jsonify({'success': False, 'message': '两次密码不一致'})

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


@app.route('/upload-video', methods=['POST'])
def upload_video():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    if 'video' not in request.files:
        return jsonify({'success': False, 'message': '没有上传文件'})

    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'message': '没有选择文件'})

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        speed_mode = request.form.get('speed_mode', 'balanced')
        vid_stride = int(request.form.get('vid_stride', 2))
        
        detection = DetectionHistory(
            user_id=session['user_id'],
            filename=filename,
            original_path=filepath,
            model_used=request.form.get('model', 'yolov5s.pt'),
            confidence=float(request.form.get('confidence', 0.25)),
            status='uploaded'
        )
        
        db.session.add(detection)
        db.session.commit()
        
        detection.speed_mode = speed_mode
        detection.vid_stride = vid_stride
        db.session.add(detection)
        db.session.commit()

        return jsonify({'success': True, 'detection_id': detection.id, 'filename': filename})

    return jsonify({'success': False, 'message': '不支持的文件格式'})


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
        {'name': 'yolov5s.pt', 'description': '快速模型 - 适合实时检测', 'size': '14MB', 'speed': '快'},
        {'name': 'yolov5m.pt', 'description': '平衡模型 - 速度精度兼顾', 'size': '41MB', 'speed': '中'},
        {'name': 'yolov5l.pt', 'description': '精确模型 - 更高检测精度', 'size': '89MB', 'speed': '慢'},
        {'name': 'yolov5x.pt', 'description': '最精确模型 - 最高精度', 'size': '166MB', 'speed': '最慢'}
    ]

    return render_template('model_management.html', username=session.get('username'), models=models)


@app.route('/metrics-display')
def metrics_display():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    metrics_data = {
        'has_results': False,
        'results': {},
        'charts': {}
    }

    train_folder = Path(app.config['TRAIN_FOLDER'])
    if train_folder.exists():
        results_csv = train_folder / 'results.csv'
        if results_csv.exists():
            metrics_data['has_results'] = True

            with open(results_csv, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if rows:
                    last_row = rows[-1]
                    metrics_data['results'] = {
                        'epoch': last_row.get('                  epoch', 'N/A').strip(),
                        'train_box_loss': last_row.get('      train/box_loss', 'N/A').strip(),
                        'train_obj_loss': last_row.get('      train/obj_loss', 'N/A').strip(),
                        'train_cls_loss': last_row.get('      train/cls_loss', 'N/A').strip(),
                        'val_box_loss': last_row.get('        val/box_loss', 'N/A').strip(),
                        'val_obj_loss': last_row.get('        val/obj_loss', 'N/A').strip(),
                        'val_cls_loss': last_row.get('        val/cls_loss', 'N/A').strip(),
                        'metrics_precision': last_row.get('   metrics/precision', 'N/A').strip(),
                        'metrics_recall': last_row.get('      metrics/recall', 'N/A').strip(),
                        'metrics_mAP50': last_row.get('  metrics/mAP_0.5', 'N/A').strip(),
                        'metrics_mAP5095': last_row.get('metrics/mAP_0.5:0.95', 'N/A').strip()
                    }

        charts = ['F1_curve.png', 'PR_curve.png', 'P_curve.png', 'R_curve.png',
                  'confusion_matrix.png', 'results.png']
        metrics_data['charts'] = [c for c in charts if (train_folder / c).exists()]

    return render_template('metrics_display.html', username=session.get('username'), metrics=metrics_data)


@app.route('/runs/train/exp/<filename>')
def serve_train_image(filename):
    return send_from_directory(app.config['TRAIN_FOLDER'], filename)


@app.route('/uploads/<filename>')
def serve_uploaded_video(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/runs/detect/<exp>/<filename>')
def serve_result_video(exp, filename):
    return send_from_directory(os.path.join(app.config['RESULTS_FOLDER'], exp), filename)


@app.route('/runs/detect/<path:filepath>')
def serve_detect_file(filepath):
    detect_root = Path(__file__).parent / 'runs' / 'detect'
    return send_from_directory(detect_root, filepath)


@app.route('/start-detection/<int:detection_id>', methods=['POST'])
def start_detection(detection_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    user_id = session['user_id']
    detection = DetectionHistory.query.get(detection_id)
    if not detection:
        return jsonify({'success': False, 'message': '检测记录不存在'})

    if detection_id in detection_processes:
        return jsonify({'success': False, 'message': '检测已在进行中'})

    detection.status = 'running'
    db.session.commit()

    model_used = detection.model_used
    confidence = detection.confidence
    speed_mode = getattr(detection, 'speed_mode', 'balanced')
    vid_stride = getattr(detection, 'vid_stride', 2)
    original_path = detection.original_path
    filename = detection.filename

    add_log(user_id, detection_id, '开始YOLO检测...', 'info')

    def run_detection():
        with app.app_context():
            try:
                add_log(user_id, detection_id, f'使用模型: {model_used}', 'info')
                add_log(user_id, detection_id, f'置信度阈值: {confidence}', 'info')
                add_log(user_id, detection_id, f'性能模式: {speed_mode}', 'info')
                add_log(user_id, detection_id, f'跳帧设置: 每{vid_stride}帧检测1次', 'info')

                detect_script = Path(__file__).parent / 'detect.py'
                
                if not detect_script.exists():
                    add_log(user_id, detection_id, '错误: detect.py 不存在', 'error')
                    det = DetectionHistory.query.get(detection_id)
                    if det:
                        det.status = 'error'
                        db.session.commit()
                    return

                add_log(user_id, detection_id, '准备执行检测...', 'info')
                
                img_size = 416
                if speed_mode == 'fast':
                    img_size = 320
                elif speed_mode == 'quality':
                    img_size = 640
                
                weights = resolve_weights(model_used)
                add_log(user_id, detection_id, f'实际使用权重: {weights}', 'info')

                cmd = [
                    sys.executable, str(detect_script),
                    '--weights', weights,
                    '--source', original_path,
                    '--data', app.config['DATA_YAML'],
                    '--conf-thres', str(confidence),
                    '--img-size', str(img_size),
                    '--vid-stride', str(vid_stride),
                    '--line-thickness', '2',
                    '--save-txt', '--save-conf',
                    '--exist-ok',
                    '--name', 'exp'
                ]

                add_log(user_id, detection_id, '执行命令: ' + ' '.join(cmd), 'info')

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding='utf-8',
                    errors='ignore',
                    bufsize=1,
                    universal_newlines=True
                )

                detection_processes[detection_id] = process

                add_log(user_id, detection_id, '检测进程已启动，正在处理...', 'info')

                while True:
                    line = process.stdout.readline()
                    if not line and process.poll() is not None:
                        break
                    if line.strip():
                        add_log(user_id, detection_id, f'[YOLO] {line.strip()}', 'info')

                process.wait()

                add_log(user_id, detection_id, f'检测进程结束，退出码: {process.returncode}', 'info')

                if process.returncode == 0:
                    add_log(user_id, detection_id, '检测成功，正在查找结果...', 'info')
                    find_and_save_result(user_id, detection_id, filename)
                else:
                    add_log(user_id, detection_id, f'检测失败，退出码: {process.returncode}', 'error')
                    det = DetectionHistory.query.get(detection_id)
                    if det:
                        det.status = 'error'
                        db.session.commit()

            except Exception as e:
                add_log(user_id, detection_id, f'发生错误: {str(e)}', 'error')
                import traceback
                add_log(user_id, detection_id, f'堆栈跟踪: {traceback.format_exc()}', 'error')
                det = DetectionHistory.query.get(detection_id)
                if det:
                    det.status = 'error'
                    db.session.commit()
            finally:
                if detection_id in detection_processes:
                    del detection_processes[detection_id]

    def find_and_save_result(uid, det_id, fname):
        runs_dir = Path(__file__).parent / 'runs' / 'detect'
        if runs_dir.exists():
            exp_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('exp')],
                            key=lambda x: os.path.getmtime(x), reverse=True)
            if exp_dirs:
                latest_exp = exp_dirs[0]
                
                add_log(uid, det_id, f'在 {latest_exp} 中查找结果...', 'info')
                
                video_files = [v for v in (list(latest_exp.glob('*.mp4')) +
                               list(latest_exp.glob('*.avi')) + list(latest_exp.glob('*.mov')))
                               if not v.stem.endswith('_web')]
                # 汇总标签统计（在视频之外，把"标签结果"展示到页面）
                summary = aggregate_labels(latest_exp / 'labels')
                add_log(uid, det_id, f'共检测到 {summary["total_objects"]} 个目标，'
                        f'风险等级: {summary["risk_level"]}', 'success')

                if video_files:
                    latest_video = max(video_files, key=lambda x: os.path.getmtime(x))
                    add_log(uid, det_id, f'找到输出视频: {latest_video.name}，正在转码为浏览器可播放格式...', 'info')
                    web_video = transcode_to_h264(str(latest_video))
                    if web_video != str(latest_video):
                        add_log(uid, det_id, f'转码完成: {Path(web_video).name}', 'success')
                    else:
                        add_log(uid, det_id, '转码不可用，使用原始视频', 'info')
                    d = DetectionHistory.query.get(det_id)
                    if d:
                        d.result_path = str(web_video)
                        d.total_objects = summary['total_objects']
                        d.result_summary = json.dumps(summary, ensure_ascii=False)
                        d.status = 'completed'
                        db.session.commit()
                    add_log(uid, det_id, '检测完成！结果已在页面展示。', 'success')
                else:
                    add_log(uid, det_id, f'在 {latest_exp} 中未找到输出视频', 'info')
                    files = list(latest_exp.iterdir())
                    add_log(uid, det_id, f'目录内容: {[f.name for f in files]}', 'info')
                    d = DetectionHistory.query.get(det_id)
                    if d:
                        d.total_objects = summary['total_objects']
                        d.result_summary = json.dumps(summary, ensure_ascii=False)
                        d.status = 'completed'
                        db.session.commit()
                    add_log(uid, det_id, '检测完成', 'success')
        else:
            add_log(uid, det_id, 'runs/detect 目录不存在', 'error')
            d = DetectionHistory.query.get(det_id)
            if d:
                d.status = 'error'
                db.session.commit()

    thread = threading.Thread(target=run_detection)
    thread.start()

    return jsonify({'success': True, 'message': '检测已启动'})


@app.route('/stop-detection/<int:detection_id>', methods=['POST'])
def stop_detection(detection_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    if detection_id in detection_processes:
        process = detection_processes[detection_id]
        process.kill()
        del detection_processes[detection_id]

        detection = DetectionHistory.query.get(detection_id)
        if detection:
            detection.status = 'stopped'
            db.session.commit()
        add_log(session['user_id'], detection_id, '检测已停止', 'info')
        return jsonify({'success': True, 'message': '检测已停止'})

    return jsonify({'success': False, 'message': '没有正在运行的检测'})


@app.route('/get-logs/<int:detection_id>')
def get_logs(detection_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '请先登录'})

    logs = SystemLog.query.filter_by(detection_id=detection_id).order_by(SystemLog.timestamp.asc()).all()
    return jsonify({
        'success': True,
        'logs': [{'id': l.id, 'message': l.message, 'type': l.log_type, 'timestamp': l.timestamp.strftime('%H:%M:%S')} for l in logs]
    })


def build_result_url(result_path):
    """把磁盘上的结果视频路径转换为可访问的 URL。"""
    if not result_path:
        return None
    try:
        rel = Path(result_path).resolve().relative_to(
            (Path(__file__).parent / 'runs' / 'detect').resolve())
        return '/runs/detect/' + rel.as_posix()
    except Exception:
        return '/runs/detect/' + Path(result_path).name


@app.route('/get-detection-status/<int:detection_id>')
def get_detection_status(detection_id):
    detection = DetectionHistory.query.get(detection_id)
    if not detection:
        return jsonify({'success': False, 'message': '检测不存在'})

    summary = None
    if detection.result_summary:
        try:
            summary = json.loads(detection.result_summary)
        except Exception:
            summary = None

    return jsonify({
        'success': True,
        'status': detection.status,
        'result_path': detection.result_path,
        'result_url': build_result_url(detection.result_path),
        'total_objects': detection.total_objects,
        'summary': summary,
    })


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        ensure_schema()

        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin')
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()

    app.run(debug=True, host='0.0.0.0', port=5000)
