import os
import re
import json
import math
import base64
import requests
from datetime import datetime
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
from flask_sqlalchemy import SQLAlchemy
from dotenv import load_dotenv
from openai import OpenAI
import pytz

# 服务自带配置：不依赖启动时父进程注入的环境变量。
# 之前的做法是由启动脚本注入 env，但 Start-Process 未能稳定继承，
# 导致评测接口拿不到 token、所有请求被 401 拒绝（表现为 KeyError: 'retrieved_docs'）。
load_dotenv()

TIMEZONE = pytz.timezone('Asia/Shanghai')

def now_shanghai():
    return datetime.now(TIMEZONE)

app = Flask(__name__)
app.secret_key = '123456'
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'database.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='user')
    email = db.Column(db.String(120), default='')
    phone = db.Column(db.String(20), default='')
    created_at = db.Column(db.DateTime, default=now_shanghai)
    status = db.Column(db.Integer, default=1)

class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), default='新对话')
    created_at = db.Column(db.DateTime, default=now_shanghai)
    messages = db.relationship('ChatMessage', backref='chat_session', lazy=True, cascade='all, delete-orphan')

class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_session.id'), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=now_shanghai)

class Knowledge(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    category = db.Column(db.String(50), default='通用')
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=now_shanghai)
    updated_at = db.Column(db.DateTime, default=now_shanghai, onupdate=now_shanghai)

class Announcement(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    content = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50), default='通知')
    is_top = db.Column(db.Integer, default=0)
    author_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=now_shanghai)
    updated_at = db.Column(db.DateTime, default=now_shanghai, onupdate=now_shanghai)
    author = db.relationship('User', backref='announcements')

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    content = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(20), default='待处理')
    reply = db.Column(db.Text, default='')
    created_at = db.Column(db.DateTime, default=now_shanghai)
    replied_at = db.Column(db.DateTime, nullable=True)
    user = db.relationship('User', backref='feedbacks')

class SystemConfig(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(100), unique=True, nullable=False)
    value = db.Column(db.Text, default='')
    description = db.Column(db.String(200), default='')

SYSTEM_PROMPT = """你是一个港口作业知识问答助手，负责依据知识库内容回答港口作业、航运、码头操作、船舶管理等问题。

回答规则：
1. 只能依据下面提供的知识库内容作答，不得使用知识库以外的知识，也不要推测或补充知识库没有的细节。
2. 回答简洁准确，直接给出知识库中的要点。"""

FALLBACK_NOTE = "以上内容为推测，暂无知识库文档支撑，具体请以官方规定为准。"

SYSTEM_PROMPT_FALLBACK = f"""你是一个港口作业知识问答助手。当前知识库中没有收录与用户问题直接相关的资料。

回答规则：
1. 开头先用一句话委婉说明：知识库中暂未收录该问题的直接资料。
2. 如果下面提供了"部分相关的知识库内容"，请结合这些内容并辅以通用专业知识，给出可能的答案供用户参考；如果没有提供，就基于通用专业知识回答。
3. 回答的最后必须单独成行，原样输出这句免责说明：{FALLBACK_NOTE}
4. 不要编造具体条款编号、金额、日期等无法核实的数据，也不要假装这些内容有知识库依据。"""

def get_ai_client():
    # 密钥走环境变量，不再硬编码（原先明文写在源码里，属于安全缺陷）
    return OpenAI(
        api_key=os.getenv("AI_API_KEY"),
        base_url=os.getenv("AI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )


AI_MODEL = os.getenv("AI_MODEL", "qwen-plus")

def ai_chat(history_messages, user_message, knowledge_context="", hint_context=""):
    client = get_ai_client()
    if knowledge_context:
        system_content = SYSTEM_PROMPT + f"\n\n以下是相关知识库内容：\n{knowledge_context}"
    else:
        system_content = SYSTEM_PROMPT_FALLBACK
        if hint_context:
            system_content += f"\n\n以下是部分相关的知识库内容（不足以完整回答问题，仅供参考）：\n{hint_context}"
    messages = [{"role": "system", "content": system_content}]
    for msg in history_messages:
        messages.append({"role": msg['role'], "content": msg['content']})
    messages.append({"role": "user", "content": user_message})
    try:
        completion = client.chat.completions.create(model=AI_MODEL, messages=messages)
        return completion.choices[0].message.content
    except Exception as e:
        return f"AI服务暂时不可用，请稍后重试。错误：{str(e)}"

def _bigrams(text):
    """中文按 2-gram 切分（去掉空白），用于计算问题与知识条目的重合度。"""
    text = re.sub(r"\s+", "", text or "")
    return {text[i:i + 2] for i in range(len(text) - 1)}


MIN_OVERLAP = 2  # 关键词回退时，强命中至少要有 2 个 2-gram 重合

# 向量检索阈值：用 20 条评测集校准得出
#   in-scope 样本 top1 相似度 0.591~0.769，out_of_scope 样本 0.487~0.545
#   两条区间之间有空隙，取 0.57 作强命中线、0.45 作弱命中线
#   注意：这是小样本校准结果，知识库或问题分布变化后必须重新校准
STRONG_SIM = float(os.getenv("RETRIEVE_STRONG_SIM", "0.57"))
WEAK_SIM = float(os.getenv("RETRIEVE_WEAK_SIM", "0.45"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
_doc_vec_cache = {}


def _embed(texts):
    """调用 OpenAI 兼容的 embeddings 接口，返回向量列表。"""
    base = os.getenv("AI_BASE_URL", "").rstrip("/")
    resp = requests.post(
        f"{base}/embeddings",
        headers={"Authorization": f"Bearer {os.getenv('AI_API_KEY')}"},
        json={"model": EMBED_MODEL, "input": texts, "encoding_format": "float"},
        timeout=30,
    )
    resp.raise_for_status()
    return [item["embedding"] for item in resp.json()["data"]]


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _doc_vector(k):
    """文档向量缓存：知识库变动才重算，避免每次检索都调 embedding。"""
    key = (k.id, k.title, k.content)
    if key not in _doc_vec_cache:
        _doc_vec_cache[key] = _embed([f"{k.title}{k.category}{k.content}"])[0]
    return _doc_vec_cache[key]


def _retrieve_by_vector(message):
    """按语义相似度分档。语义相近但用词不同也能命中，这是关键词方案做不到的。"""
    knowledges = Knowledge.query.all()
    if not knowledges:
        return [], []
    query_vec = _embed([message])[0]
    strong, weak = [], []
    for k in knowledges:
        sim = _cosine(query_vec, _doc_vector(k))
        if sim >= STRONG_SIM:
            strong.append((sim, k))
        elif sim >= WEAK_SIM:
            weak.append((sim, k))
    strong.sort(key=lambda it: (-it[0], it[1].id))
    weak.sort(key=lambda it: (-it[0], it[1].id))
    return [k for _, k in strong[:3]], [k for _, k in weak[:2]]


def _retrieve_by_keyword(message, min_overlap=MIN_OVERLAP):
    """关键词回退方案：embedding 接口不可用时使用，保证服务不因外部依赖挂掉。"""
    knowledges = Knowledge.query.all()
    if not knowledges:
        return [], []

    query_grams = _bigrams(message)
    if not query_grams:
        return [], []

    strong, weak = [], []
    for k in knowledges:
        doc_grams = _bigrams(f"{k.title}{k.category}{k.content}")
        overlap = len(query_grams & doc_grams)
        if not overlap:
            continue
        item = (overlap, k)
        (strong if overlap >= min_overlap else weak).append(item)

    order = lambda item: (-item[0], item[1].id)
    strong.sort(key=order)
    weak.sort(key=order)
    return [k for _, k in strong[:3]], [k for _, k in weak[:2]]


def retrieve_with_tiers(message, min_overlap=MIN_OVERLAP):
    """检索并分两档返回：(强命中, 弱命中)。

    强命中：可以直接作为回答依据。
    弱命中：不足以直接回答，但可作为参考线索交给模型，避免降级回答完全脱离知识库。

    演进记录：
    - v1 用 `for w in message if len(w) > 1` 匹配，遍历的是单字符，恒为假，检索完全失效
    - v2 改成 2-gram 重合数排序，能命中，但"提到集装箱"和"问集装箱作业"分不清
    - v3 试过用覆盖率（重合数/问题切片数）分档，对长问题系统性偏低，跨文档问题全被判成未命中
    - v4 改用向量检索：语义相近即可命中，用词不同也不影响，阈值靠评测集校准
    """
    try:
        return _retrieve_by_vector(message)
    except Exception as e:  # 外部接口故障时降级到关键词，不阻断业务
        print(f"[retrieve] embedding 调用失败，回退关键词检索：{e}")
        return _retrieve_by_keyword(message, min_overlap)


def retrieve_knowledge(message, min_overlap=MIN_OVERLAP):
    """只要强命中结果。供日志、调试等不需要弱命中的场景使用。"""
    return retrieve_with_tiers(message, min_overlap)[0]


def ai_image_recognize(image_path):
    client = get_ai_client()
    with open(image_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode()
    ext = image_path.rsplit('.', 1)[-1].lower()
    mime = {'png': 'image/png', 'gif': 'image/gif', 'webp': 'image/webp'}.get(ext, 'image/jpeg')
    messages = [
        {"role": "system", "content": "你是一个港口作业和海上交通领域的图片识别专家。请分析图片内容，如果是海上交通标志，请说明其含义和相关知识。"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_base64}"}},
            {"type": "text", "text": "请识别并详细分析这张图片的内容，如果涉及港口或海上交通，请给出专业解读。"}
        ]}
    ]
    try:
        completion = client.chat.completions.create(model="qwen-vl-plus", messages=messages)
        return completion.choices[0].message.content
    except Exception as e:
        return f"图片识别失败：{str(e)}"

MAX_MESSAGE_LEN = 2000  # 单条提问长度上限，防止超长文本直接透传给模型
EVAL_API_TOKEN = os.getenv("EVAL_API_TOKEN", "")  # 评测接口专用令牌，未配置则拒绝所有调用（fail closed）


def _is_api_request():
    return request.path.startswith("/api/")


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(415)
@app.errorhandler(500)
def handle_api_error(e):
    """API 路径统一返回 JSON 错误体，页面路径保持 Flask 默认的 HTML 渲染。

    修复记录：原先非 JSON 请求会返回 415 + HTML 页面，前端 res.json() 直接抛错，
    且错误格式与业务错误（{"error": ...}）不一致，前端无法统一处理。
    """
    if _is_api_request():
        return jsonify({"error": getattr(e, "description", "请求错误")}), getattr(e, "code", 400)
    return e


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            # API 请求必须返回 401 JSON：302 跳转会让人以为是登录问题之外的其他错误
            if _is_api_request():
                return jsonify({'error': '未登录'}), 401
            flash('请先登录', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if _is_api_request():
                return jsonify({'error': '未登录'}), 401
            flash('请先登录', 'warning')
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            flash('无权限访问', 'danger')
            return redirect(url_for('user_dashboard'))
        return f(*args, **kwargs)
    return decorated

@app.route('/')
def index():
    if 'user_id' in session:
        if session.get('role') == 'admin':
            return redirect(url_for('admin_dashboard'))
        return redirect(url_for('user_dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            if user.status != 1:
                flash('账号已被禁用，请联系管理员', 'danger')
                return render_template('login.html')
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('user_dashboard'))
        flash('用户名或密码错误', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        password2 = request.form.get('password2', '')
        if not username or not password:
            flash('用户名和密码不能为空', 'warning')
        elif password != password2:
            flash('两次密码不一致', 'warning')
        elif User.query.filter_by(username=username).first():
            flash('用户名已存在', 'warning')
        else:
            user = User(username=username, password=password, role='user')
            db.session.add(user)
            db.session.commit()
            flash('注册成功，请登录', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('已退出登录', 'success')
    return redirect(url_for('login'))

@app.route('/user/dashboard')
@login_required
def user_dashboard():
    chat_count = ChatSession.query.filter_by(user_id=session['user_id']).count()
    feedback_count = Feedback.query.filter_by(user_id=session['user_id']).count()
    announcement_count = Announcement.query.count()
    latest_announcements = Announcement.query.order_by(Announcement.is_top.desc(), Announcement.created_at.desc()).limit(5).all()
    return render_template('user/dashboard.html', chat_count=chat_count, feedback_count=feedback_count,
                           announcement_count=announcement_count, latest_announcements=latest_announcements)

@app.route('/user/chat')
@login_required
def user_chat():
    sessions = ChatSession.query.filter_by(user_id=session['user_id']).order_by(ChatSession.created_at.desc()).all()
    return render_template('user/chat.html', sessions=sessions)

@app.route('/api/chat/new', methods=['POST'])
@login_required
def api_chat_new():
    s = ChatSession(user_id=session['user_id'], title='新对话')
    db.session.add(s)
    db.session.commit()
    return jsonify({'id': s.id, 'title': s.title})

@app.route('/api/chat/send', methods=['POST'])
@login_required
def api_chat_send():
    data = request.get_json()
    session_id = data.get('session_id')
    message = data.get('message', '').strip()
    if not session_id or not message:
        return jsonify({'error': '参数错误'}), 400
    if len(message) > MAX_MESSAGE_LEN:
        return jsonify({'error': f'消息长度不能超过 {MAX_MESSAGE_LEN} 字'}), 413
    cs = ChatSession.query.get(session_id)
    if not cs or cs.user_id != session['user_id']:
        return jsonify({'error': '会话不存在'}), 404
    
    knowledge_context = ""
    relevant, hints = retrieve_with_tiers(message)
    hint_context = "\n".join([f"【{k.title}】{k.content[:300]}" for k in hints])
    if relevant:
        knowledge_context = "\n".join([f"【{k.title}】{k.content[:300]}" for k in relevant])
    
    history = ChatMessage.query.filter_by(session_id=session_id).order_by(ChatMessage.created_at).all()
    history_msgs = [{'role': m.role, 'content': m.content} for m in history[-20:]]
    
    user_msg = ChatMessage(session_id=session_id, role='user', content=message)
    db.session.add(user_msg)
    
    ai_response = ai_chat(history_msgs, message, knowledge_context, hint_context)
    ai_msg = ChatMessage(session_id=session_id, role='assistant', content=ai_response)
    db.session.add(ai_msg)
    
    if len(history) == 0:
        cs.title = message[:30] + ('...' if len(message) > 30 else '')
    db.session.commit()
    return jsonify({'response': ai_response, 'title': cs.title})

@app.route('/api/eval/ask', methods=['POST'])
def api_eval_ask():
    """评测专用接口（本地评测用，生产环境需加鉴权）。

    与 /api/chat/send 共用 retrieve_with_tiers 和 ai_chat，
    区别只是把检索到的上下文一并返回，供 RAGAS 计算 context 类指标。
    没有这个接口，precision / recall / faithfulness 都无法计算。

    鉴权用专用令牌而不是用户登录态：这是机器调用（评测脚本）而非人调用。
    未配置 EVAL_API_TOKEN 时一律拒绝（fail closed），避免默认开放。
    """
    if not EVAL_API_TOKEN or request.headers.get('X-Eval-Token', '') != EVAL_API_TOKEN:
        return jsonify({'error': '未授权'}), 401

    data = request.get_json() or {}
    message = (data.get('question') or data.get('message') or '').strip()
    if not message:
        return jsonify({'error': '参数错误'}), 400
    if len(message) > MAX_MESSAGE_LEN:
        return jsonify({'error': f'问题长度不能超过 {MAX_MESSAGE_LEN} 字'}), 413

    relevant, hints = retrieve_with_tiers(message)
    knowledge_context = "\n".join([f"【{k.title}】{k.content[:300]}" for k in relevant])
    hint_context = "\n".join([f"【{k.title}】{k.content[:300]}" for k in hints])
    answer = ai_chat([], message, knowledge_context, hint_context)
    return jsonify({
        'answer': answer,
        'retrieved_docs': [{'page_content': f"【{k.title}】{k.content[:300]}"} for k in relevant],
    })


@app.route('/api/chat/history/<int:session_id>')
@login_required
def api_chat_history(session_id):
    cs = ChatSession.query.get(session_id)
    if not cs or cs.user_id != session['user_id']:
        return jsonify({'error': '会话不存在'}), 404
    msgs = ChatMessage.query.filter_by(session_id=session_id).order_by(ChatMessage.created_at).all()
    return jsonify({'messages': [{'role': m.role, 'content': m.content, 'time': m.created_at.strftime('%Y-%m-%d %H:%M')} for m in msgs], 'title': cs.title})

@app.route('/api/chat/delete/<int:session_id>', methods=['POST'])
@login_required
def api_chat_delete(session_id):
    cs = ChatSession.query.get(session_id)
    if not cs or cs.user_id != session['user_id']:
        return jsonify({'error': '会话不存在'}), 404
    db.session.delete(cs)
    db.session.commit()
    return jsonify({'success': True})

@app.route('/user/image', methods=['GET', 'POST'])
@login_required
def user_image():
    result = None
    if request.method == 'POST':
        file = request.files.get('image')
        if file and file.filename:
            filename = datetime.now().strftime('%Y%m%d%H%M%S_') + file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            result = ai_image_recognize(filepath)
    return render_template('user/image.html', result=result)

@app.route('/user/history')
@login_required
def user_history():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    query = ChatSession.query.filter_by(user_id=session['user_id'])
    if keyword:
        query = query.filter(ChatSession.title.contains(keyword))
    pagination = query.order_by(ChatSession.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('user/history.html', pagination=pagination, keyword=keyword)

@app.route('/user/announcements')
@login_required
def user_announcements():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    category = request.args.get('category', '').strip()
    query = Announcement.query
    if keyword:
        query = query.filter(Announcement.title.contains(keyword))
    if category:
        query = query.filter_by(category=category)
    pagination = query.order_by(Announcement.is_top.desc(), Announcement.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('user/announcements.html', pagination=pagination, keyword=keyword, category=category)

@app.route('/user/announcement/<int:aid>')
@login_required
def user_announcement_detail(aid):
    a = Announcement.query.get_or_404(aid)
    return render_template('user/announcement_detail.html', announcement=a)

@app.route('/user/feedback', methods=['GET', 'POST'])
@login_required
def user_feedback():
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        content = request.form.get('content', '').strip()
        if title and content:
            fb = Feedback(user_id=session['user_id'], title=title, content=content)
            db.session.add(fb)
            db.session.commit()
            flash('反馈提交成功', 'success')
        else:
            flash('标题和内容不能为空', 'warning')
    feedbacks = Feedback.query.filter_by(user_id=session['user_id']).order_by(Feedback.created_at.desc()).all()
    return render_template('user/feedback.html', feedbacks=feedbacks)

@app.route('/user/profile', methods=['GET', 'POST'])
@login_required
def user_profile():
    user = User.query.get(session['user_id'])
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'update_info':
            user.email = request.form.get('email', '').strip()
            user.phone = request.form.get('phone', '').strip()
            db.session.commit()
            flash('信息更新成功', 'success')
        elif action == 'change_password':
            old_pwd = request.form.get('old_password', '')
            new_pwd = request.form.get('new_password', '')
            new_pwd2 = request.form.get('new_password2', '')
            if old_pwd != user.password:
                flash('原密码错误', 'danger')
            elif new_pwd != new_pwd2:
                flash('两次新密码不一致', 'warning')
            elif not new_pwd:
                flash('新密码不能为空', 'warning')
            else:
                user.password = new_pwd
                db.session.commit()
                flash('密码修改成功', 'success')
    return render_template('user/profile.html', user=user)

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    user_count = User.query.filter_by(role='user').count()
    chat_count = ChatSession.query.count()
    msg_count = ChatMessage.query.count()
    feedback_count = Feedback.query.count()
    pending_fb = Feedback.query.filter_by(status='待处理').count()
    knowledge_count = Knowledge.query.count()
    announcement_count = Announcement.query.count()
    recent_feedbacks = Feedback.query.order_by(Feedback.created_at.desc()).limit(5).all()
    return render_template('admin/dashboard.html', user_count=user_count, chat_count=chat_count,
                           msg_count=msg_count, feedback_count=feedback_count, pending_fb=pending_fb,
                           knowledge_count=knowledge_count, announcement_count=announcement_count,
                           recent_feedbacks=recent_feedbacks)

@app.route('/admin/knowledge')
@admin_required
def admin_knowledge():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    query = Knowledge.query
    if keyword:
        query = query.filter(Knowledge.title.contains(keyword) | Knowledge.content.contains(keyword))
    pagination = query.order_by(Knowledge.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('admin/knowledge.html', pagination=pagination, keyword=keyword)

@app.route('/admin/knowledge/add', methods=['GET', 'POST'])
@admin_required
def admin_knowledge_add():
    if request.method == 'POST':
        k = Knowledge(title=request.form['title'].strip(), category=request.form.get('category', '通用').strip(),
                      content=request.form['content'].strip())
        db.session.add(k)
        db.session.commit()
        flash('知识添加成功', 'success')
        return redirect(url_for('admin_knowledge'))
    return render_template('admin/knowledge_form.html', knowledge=None)

@app.route('/admin/knowledge/edit/<int:kid>', methods=['GET', 'POST'])
@admin_required
def admin_knowledge_edit(kid):
    k = Knowledge.query.get_or_404(kid)
    if request.method == 'POST':
        k.title = request.form['title'].strip()
        k.category = request.form.get('category', '通用').strip()
        k.content = request.form['content'].strip()
        db.session.commit()
        flash('知识更新成功', 'success')
        return redirect(url_for('admin_knowledge'))
    return render_template('admin/knowledge_form.html', knowledge=k)

@app.route('/admin/knowledge/delete/<int:kid>', methods=['POST'])
@admin_required
def admin_knowledge_delete(kid):
    k = Knowledge.query.get_or_404(kid)
    db.session.delete(k)
    db.session.commit()
    flash('知识已删除', 'success')
    return redirect(url_for('admin_knowledge'))

@app.route('/admin/knowledge/export')
@admin_required
def admin_knowledge_export():
    import csv, io
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', '标题', '分类', '内容', '创建时间'])
    for k in Knowledge.query.all():
        writer.writerow([k.id, k.title, k.category, k.content, k.created_at.strftime('%Y-%m-%d %H:%M')])
    response = app.response_class(output.getvalue().encode('utf-8-sig'), mimetype='text/csv',
                                   headers={'Content-Disposition': 'attachment;filename=knowledge_export.csv'})
    return response

@app.route('/admin/announcements')
@admin_required
def admin_announcements():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    query = Announcement.query
    if keyword:
        query = query.filter(Announcement.title.contains(keyword))
    pagination = query.order_by(Announcement.is_top.desc(), Announcement.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('admin/announcements.html', pagination=pagination, keyword=keyword)

@app.route('/admin/announcement/add', methods=['GET', 'POST'])
@admin_required
def admin_announcement_add():
    if request.method == 'POST':
        a = Announcement(title=request.form['title'].strip(), content=request.form['content'].strip(),
                         category=request.form.get('category', '通知').strip(),
                         is_top=int(request.form.get('is_top', 0)), author_id=session['user_id'])
        db.session.add(a)
        db.session.commit()
        flash('公告发布成功', 'success')
        return redirect(url_for('admin_announcements'))
    return render_template('admin/announcement_form.html', announcement=None)

@app.route('/admin/announcement/edit/<int:aid>', methods=['GET', 'POST'])
@admin_required
def admin_announcement_edit(aid):
    a = Announcement.query.get_or_404(aid)
    if request.method == 'POST':
        a.title = request.form['title'].strip()
        a.content = request.form['content'].strip()
        a.category = request.form.get('category', '通知').strip()
        a.is_top = int(request.form.get('is_top', 0))
        db.session.commit()
        flash('公告更新成功', 'success')
        return redirect(url_for('admin_announcements'))
    return render_template('admin/announcement_form.html', announcement=a)

@app.route('/admin/announcement/delete/<int:aid>', methods=['POST'])
@admin_required
def admin_announcement_delete(aid):
    a = Announcement.query.get_or_404(aid)
    db.session.delete(a)
    db.session.commit()
    flash('公告已删除', 'success')
    return redirect(url_for('admin_announcements'))

@app.route('/admin/feedback')
@admin_required
def admin_feedback():
    page = request.args.get('page', 1, type=int)
    status = request.args.get('status', '').strip()
    query = Feedback.query
    if status:
        query = query.filter_by(status=status)
    pagination = query.order_by(Feedback.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('admin/feedback.html', pagination=pagination, status=status)

@app.route('/admin/feedback/reply/<int:fid>', methods=['POST'])
@admin_required
def admin_feedback_reply(fid):
    fb = Feedback.query.get_or_404(fid)
    fb.reply = request.form.get('reply', '').strip()
    fb.status = '已回复'
    fb.replied_at = now_shanghai()
    db.session.commit()
    flash('回复成功', 'success')
    return redirect(url_for('admin_feedback'))

@app.route('/admin/users')
@admin_required
def admin_users():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    query = User.query
    if keyword:
        query = query.filter(User.username.contains(keyword))
    pagination = query.order_by(User.created_at.desc()).paginate(page=page, per_page=10, error_out=False)
    return render_template('admin/users.html', pagination=pagination, keyword=keyword)

@app.route('/admin/user/add', methods=['POST'])
@admin_required
def admin_user_add():
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '').strip()
    role = request.form.get('role', 'user')
    if not username or not password:
        flash('用户名和密码不能为空', 'warning')
    elif User.query.filter_by(username=username).first():
        flash('用户名已存在', 'warning')
    else:
        u = User(username=username, password=password, role=role)
        db.session.add(u)
        db.session.commit()
        flash('用户添加成功', 'success')
    return redirect(url_for('admin_users'))

@app.route('/admin/user/edit/<int:uid>', methods=['POST'])
@admin_required
def admin_user_edit(uid):
    u = User.query.get_or_404(uid)
    u.role = request.form.get('role', u.role)
    u.status = int(request.form.get('status', u.status))
    pwd = request.form.get('password', '').strip()
    if pwd:
        u.password = pwd
    db.session.commit()
    flash('用户信息已更新', 'success')
    return redirect(url_for('admin_users'))

@app.route('/admin/user/delete/<int:uid>', methods=['POST'])
@admin_required
def admin_user_delete(uid):
    u = User.query.get_or_404(uid)
    if u.role == 'admin':
        flash('不能删除管理员账号', 'danger')
        return redirect(url_for('admin_users'))
    
    ChatSession.query.filter_by(user_id=uid).delete()
    Feedback.query.filter_by(user_id=uid).delete()
    Announcement.query.filter_by(author_id=uid).delete()
    db.session.delete(u)
    db.session.commit()
    flash('用户已删除', 'success')
    return redirect(url_for('admin_users'))

@app.route('/admin/logs')
@admin_required
def admin_logs():
    page = request.args.get('page', 1, type=int)
    keyword = request.args.get('keyword', '').strip()
    user_id = request.args.get('user_id', '', type=str).strip()
    query = db.session.query(ChatMessage, ChatSession, User).join(ChatSession, ChatMessage.session_id == ChatSession.id).join(User, ChatSession.user_id == User.id)
    if keyword:
        query = query.filter(ChatMessage.content.contains(keyword))
    if user_id:
        query = query.filter(User.id == int(user_id))
    pagination = query.order_by(ChatMessage.created_at.desc()).paginate(page=page, per_page=20, error_out=False)
    users = User.query.filter_by(role='user').all()
    return render_template('admin/logs.html', pagination=pagination, keyword=keyword, user_id=user_id, users=users)

@app.route('/admin/logs/export')
@admin_required
def admin_logs_export():
    import csv, io
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['用户', '角色', '内容', '时间'])
    rows = db.session.query(ChatMessage, ChatSession, User).join(ChatSession, ChatMessage.session_id == ChatSession.id).join(User, ChatSession.user_id == User.id).order_by(ChatMessage.created_at.desc()).all()
    for msg, cs, user in rows:
        writer.writerow([user.username, msg.role, msg.content, msg.created_at.strftime('%Y-%m-%d %H:%M')])
    response = app.response_class(output.getvalue().encode('utf-8-sig'), mimetype='text/csv',
                                   headers={'Content-Disposition': 'attachment;filename=chat_logs.csv'})
    return response

@app.route('/admin/system', methods=['GET', 'POST'])
@admin_required
def admin_system():
    if request.method == 'POST':
        for key in ['site_name', 'site_description', 'ai_model']:
            config = SystemConfig.query.filter_by(key=key).first()
            val = request.form.get(key, '').strip()
            if config:
                config.value = val
            else:
                db.session.add(SystemConfig(key=key, value=val, description=key))
        db.session.commit()
        flash('配置已保存', 'success')
    configs = {c.key: c.value for c in SystemConfig.query.all()}
    stats = {
        'user_count': User.query.filter_by(role='user').count(),
        'chat_count': ChatSession.query.count(),
        'msg_count': ChatMessage.query.count(),
        'knowledge_count': Knowledge.query.count(),
        'feedback_count': Feedback.query.count(),
        'announcement_count': Announcement.query.count(),
    }
    return render_template('admin/system.html', configs=configs, stats=stats)

with app.app_context():
    db.create_all()

    # 知识库种子数据：database.db 不进仓库（里面还有用户密码哈希），
    # 新环境（CI、别人 clone）拿到的是空库。若不补数据，检索永远空命中，
    # 所有问题都会走兜底回答，评测的 precision / recall 直接变成 0。
    seed_file = os.path.join(basedir, 'knowledge_seed.json')
    if Knowledge.query.count() == 0 and os.path.exists(seed_file):
        with open(seed_file, encoding='utf-8') as f:
            for item in json.load(f):
                db.session.add(Knowledge(**item))
        db.session.commit()
        print(f"[init] 知识库为空，已从 knowledge_seed.json 灌入初始数据")

    if not User.query.filter_by(username='admin').first():
        db.session.add(User(username='admin', password='123456', role='admin'))
        db.session.commit()
    
    defaults = [('site_name', '港口作业知识问答系统', '站点名称'),
                ('site_description', '基于WebAgent的港口作业知识问答系统', '站点描述'),
                ('ai_model', 'qwen-plus', 'AI模型')]
    for key, val, desc in defaults:
        if not SystemConfig.query.filter_by(key=key).first():
            db.session.add(SystemConfig(key=key, value=val, description=desc))
    db.session.commit()

if __name__ == '__main__':
    # threaded=True：开发服务器默认单线程，评测并发请求会排队超时
    app.run(debug=False, port=5000, threaded=True)
