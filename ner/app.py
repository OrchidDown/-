# -*- coding: utf-8 -*-
"""
Flask Web 应用主入口
关键信息抽取系统 - NER Web 服务
"""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import time
import logging
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from functools import wraps

from modules.ner_model import get_model, NERModel
from modules.data_processor import TextProcessor, ResultExporter, FileParser

# 创建 Flask 应用
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB 文件大小限制
app.config['SECRET_KEY'] = 'ner-system-secret-key-2025'


def cors_response(response):
    """添加 CORS 头"""
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response


@app.after_request
def after_request(response):
    return cors_response(response)


@app.route('/api/ner/predict', methods=['OPTIONS'])
@app.route('/api/ner/batch', methods=['OPTIONS'])
@app.route('/api/file/upload', methods=['OPTIONS'])
@app.route('/api/export/<path:format_type>', methods=['OPTIONS'])
@app.route('/api/statistics', methods=['OPTIONS'])
@app.route('/api/health', methods=['OPTIONS'])
def options_handler(*args, **kwargs):
    return ''

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 确保日志目录存在
os.makedirs('logs', exist_ok=True)

# NER 模型实例（延迟加载）
ner_model = None


def get_ner_model():
    """获取 NER 模型（懒加载）"""
    global ner_model
    if ner_model is None:
        try:
            # 尝试加载已训练的模型
            model_path = os.path.join(os.path.dirname(__file__), "models", "bert_bilstm_attention_crf.pth")
            bert_path = os.path.join(os.path.dirname(__file__), "pretrained_models", "chinese-bert-wwm-ext")

            if os.path.exists(model_path):
                ner_model = NERModel().load(model_path, bert_path)
                logger.info("NER 模型加载成功")
            else:
                # 模型不存在，返回 None，提示用户
                logger.warning("未找到训练好的模型文件，请先运行训练脚本")
                ner_model = None
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            ner_model = None
    return ner_model


# ============================================================
# 路由定义
# ============================================================

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/ner/predict', methods=['POST'])
def ner_predict():
    """
    单条文本 NER 预测接口
    请求参数: { "text": "待分析文本" }
    返回: { "success": true, "data": { "text": "", "entities": [], ... } }
    """
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({
                "success": False,
                "error": "缺少 text 参数"
            }), 400

        text = data['text'].strip()

        if not text:
            return jsonify({
                "success": False,
                "error": "文本不能为空"
            }), 400

        # 检测无效字符
        invalid_positions = TextProcessor.detect_invalid_chars(text)
        if invalid_positions:
            return jsonify({
                "success": False,
                "error": "文本包含非法的控制字符",
                "invalid_positions": invalid_positions[:20]  # 只返回前20个
            }), 400

        # 清洗文本
        text = TextProcessor.clean_text(text)

        # 获取模型
        model = get_ner_model()
        if model is None:
            return jsonify({
                "success": False,
                "error": "NER 模型未加载，请先训练模型或确认模型文件存在"
            }), 503

        # 执行预测
        start_time = time.time()
        result = model.predict(text)
        elapsed_time = time.time() - start_time

        # 添加处理时间
        result["processing_time"] = round(elapsed_time, 3)
        result["timestamp"] = datetime.now().isoformat()

        # 计算统计信息
        stats = ResultExporter._calc_statistics(result["entities"])
        result["statistics"] = stats

        logger.info(f"文本 NER 预测完成，实体数: {len(result['entities'])}，耗时: {elapsed_time:.3f}s")

        return jsonify({
            "success": True,
            "data": result
        })

    except Exception as e:
        logger.error(f"NER 预测出错: {e}")
        return jsonify({
            "success": False,
            "error": f"预测出错: {str(e)}"
        }), 500


@app.route('/api/ner/batch', methods=['POST'])
def ner_batch():
    """
    批量文本 NER 预测接口
    请求参数: { "texts": ["文本1", "文本2", ...] }
    返回: { "success": true, "data": { "results": [...], "total": N } }
    """
    try:
        data = request.get_json()

        if not data or 'texts' not in data:
            return jsonify({
                "success": False,
                "error": "缺少 texts 参数"
            }), 400

        texts = data['texts']
        if not isinstance(texts, list):
            return jsonify({
                "success": False,
                "error": "texts 必须是数组"
            }), 400

        if len(texts) > 100:
            return jsonify({
                "success": False,
                "error": "单次批量处理最多支持 100 条文本"
            }), 400

        # 清洗文本
        cleaned_texts = []
        for text in texts:
            text = TextProcessor.clean_text(text.strip())
            if text:
                cleaned_texts.append(text)

        if not cleaned_texts:
            return jsonify({
                "success": False,
                "error": "所有文本为空"
            }), 400

        # 获取模型
        model = get_ner_model()
        if model is None:
            return jsonify({
                "success": False,
                "error": "NER 模型未加载"
            }), 503

        # 批量预测
        start_time = time.time()
        results = []
        total_entities = 0

        for text in cleaned_texts:
            result = model.predict(text)
            stats = ResultExporter._calc_statistics(result["entities"])
            result["statistics"] = stats
            results.append(result)
            total_entities += len(result["entities"])

        elapsed_time = time.time() - start_time

        logger.info(f"批量 NER 预测完成，文本数: {len(results)}，实体总数: {total_entities}，耗时: {elapsed_time:.3f}s")

        return jsonify({
            "success": True,
            "data": {
                "results": results,
                "total": len(results),
                "total_entities": total_entities,
                "processing_time": round(elapsed_time, 3),
                "timestamp": datetime.now().isoformat()
            }
        })

    except Exception as e:
        logger.error(f"批量 NER 预测出错: {e}")
        return jsonify({
            "success": False,
            "error": f"批量预测出错: {str(e)}"
        }), 500


@app.route('/api/file/upload', methods=['POST'])
def file_upload():
    """
    文件上传接口
    支持: TXT, CSV 格式
    返回: { "success": true, "filename": "", "texts": [...], "count": N }
    """
    try:
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "没有上传文件"
            }), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "文件名为空"
            }), 400

        # 安全检查文件名
        filename = secure_filename(file.filename)

        # 检查文件扩展名
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ['.txt', '.csv']:
            return jsonify({
                "success": False,
                "error": f"不支持的文件格式: {ext}，仅支持 .txt 和 .csv"
            }), 400

        # 保存文件
        upload_dir = os.path.join(os.path.dirname(__file__), 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        filepath = os.path.join(upload_dir, f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{filename}")
        file.save(filepath)

        try:
            # 解析文件
            texts = FileParser.parse(filepath)
        finally:
            # 清理上传的文件
            try:
                os.remove(filepath)
            except Exception:
                pass

        logger.info(f"文件上传处理完成: {filename}，解析文本数: {len(texts)}")

        return jsonify({
            "success": True,
            "filename": filename,
            "texts": texts,
            "count": len(texts)
        })

    except Exception as e:
        logger.error(f"文件上传处理出错: {e}")
        return jsonify({
            "success": False,
            "error": f"文件处理出错: {str(e)}"
        }), 500


@app.route('/api/export/<format_type>', methods=['POST'])
def export_result(format_type):
    """
    导出结果接口
    支持格式: json, csv, text
    """
    try:
        data = request.get_json()

        if not data or 'result' not in data:
            return jsonify({
                "success": False,
                "error": "缺少 result 参数"
            }), 400

        ner_result = data['result']

        if format_type == 'json':
            content = ResultExporter.to_json(ner_result)
            mimetype = 'application/json'
            filename = f'ner_result_{datetime.now().strftime("%Y%m%d%H%M%S")}.json'
        elif format_type == 'csv':
            content = ResultExporter.to_csv(ner_result)
            mimetype = 'text/csv'
            filename = f'ner_result_{datetime.now().strftime("%Y%m%d%H%M%S")}.csv'
        elif format_type == 'text':
            content = ResultExporter.to_text(ner_result)
            mimetype = 'text/plain'
            filename = f'ner_result_{datetime.now().strftime("%Y%m%d%H%M%S")}.txt'
        else:
            return jsonify({
                "success": False,
                "error": f"不支持的导出格式: {format_type}"
            }), 400

        return jsonify({
            "success": True,
            "content": content,
            "filename": filename,
            "mimetype": mimetype
        })

    except Exception as e:
        logger.error(f"导出出错: {e}")
        return jsonify({
            "success": False,
            "error": f"导出出错: {str(e)}"
        }), 500


@app.route('/api/statistics', methods=['POST'])
def get_statistics():
    """
    获取统计信息接口
    """
    try:
        data = request.get_json()

        if not data or 'results' not in data:
            return jsonify({
                "success": False,
                "error": "缺少 results 参数"
            }), 400

        results = data['results']

        # 合并所有实体的统计
        total_entities = 0
        type_stats = {}

        for result in results:
            stats = result.get("statistics", {})
            total_entities += stats.get("total", 0)

            for entity_type, count in stats.get("by_type", {}).items():
                type_stats[entity_type] = type_stats.get(entity_type, 0) + count

        return jsonify({
            "success": True,
            "data": {
                "total_documents": len(results),
                "total_entities": total_entities,
                "type_stats": type_stats,
                "type_names": {
                    "PER": "人名",
                    "ORG": "组织",
                    "LOC": "地点",
                    "GPE": "地理政治实体"
                }
            }
        })

    except Exception as e:
        logger.error(f"统计接口出错: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    model_loaded = get_ner_model() is not None

    return jsonify({
        "success": True,
        "status": "healthy",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    })


# ============================================================
# 错误处理
# ============================================================

@app.errorhandler(413)
def request_entity_too_large(e):
    """文件过大"""
    return jsonify({
        "success": False,
        "error": "文件大小超过 50MB 限制"
    }), 413


@app.errorhandler(404)
def not_found(e):
    """404 错误"""
    return jsonify({
        "success": False,
        "error": "页面不存在"
    }), 404


@app.errorhandler(500)
def server_error(e):
    """服务器错误"""
    logger.error(f"服务器错误: {e}")
    return jsonify({
        "success": False,
        "error": "服务器内部错误"
    }), 500


# ============================================================
# 启动应用
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  关键信息抽取系统 - NER Web 服务")
    print("  访问地址: http://localhost:5000")
    print("=" * 60)

    # 检查模型是否存在
    model_path = os.path.join(os.path.dirname(__file__), "models", "bert_bilstm_attention_crf.pth")
    if not os.path.exists(model_path):
        print("\n[警告] 未找到训练好的模型文件!")
        print(f"  期望路径: {model_path}")
        print("  请先运行 BERT_BiLSTM_Attention_CRF_Training.ipynb 训练模型")
        print()

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )
