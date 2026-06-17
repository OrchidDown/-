/**
 * 关键信息抽取系统 - 前端交互脚本
 * 实现论文所述的完整交互功能
 */

// ============================================================
// 全局状态
// ============================================================

const AppState = {
    currentResult: null,      // 当前分析结果
    batchResults: [],          // 批量分析结果
    uploadedTexts: [],        // 上传文件的文本
    selectedEntity: null       // 当前选中的实体
};

// ============================================================
// DOM 元素引用
// ============================================================

const Elements = {
    // 左侧面板
    textInput: document.getElementById('textInput'),
    charCount: document.getElementById('charCount'),
    fileInput: document.getElementById('fileInput'),
    fileUploadArea: document.getElementById('fileUploadArea'),
    fileSelected: document.getElementById('fileSelected'),
    fileName: document.getElementById('fileName'),
    fileTextCount: document.getElementById('fileTextCount'),
    batchProcessBtn: document.getElementById('batchProcessBtn'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    clearBtn: document.getElementById('clearBtn'),
    exportJson: document.getElementById('exportJson'),
    exportCsv: document.getElementById('exportCsv'),
    exportText: document.getElementById('exportText'),

    // 中央面板
    resultDisplay: document.getElementById('resultDisplay'),
    loadingOverlay: document.getElementById('loadingOverlay'),
    copyResultBtn: document.getElementById('copyResultBtn'),

    // 右侧面板
    totalEntities: document.getElementById('totalEntities'),
    docCount: document.getElementById('docCount'),
    barChart: document.getElementById('barChart'),
    entityFilter: document.getElementById('entityFilter'),
    entityList: document.getElementById('entityList'),

    // 提示和菜单
    toastContainer: document.getElementById('toastContainer'),
    entityTooltip: document.getElementById('entityTooltip'),
    contextMenu: document.getElementById('contextMenu')
};

// ============================================================
// 工具函数
// ============================================================

/**
 * 显示 Toast 提示
 */
function showToast(message, type = 'info', duration = 3000) {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const icons = {
        success: 'fa-check-circle',
        error: 'fa-times-circle',
        warning: 'fa-exclamation-triangle',
        info: 'fa-info-circle'
    };

    toast.innerHTML = `
        <i class="fas ${icons[type] || icons.info}"></i>
        <span>${message}</span>
    `;

    Elements.toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, duration);
}

/**
 * 显示/隐藏加载动画
 */
function setLoading(show) {
    Elements.loadingOverlay.style.display = show ? 'flex' : 'none';
}

/**
 * 禁用/启用按钮
 */
function setButtonsDisabled(disabled) {
    Elements.analyzeBtn.disabled = disabled;
    Elements.batchProcessBtn.disabled = disabled;
    Elements.exportJson.disabled = disabled;
    Elements.exportCsv.disabled = disabled;
    Elements.exportText.disabled = disabled;
    Elements.copyResultBtn.disabled = disabled;
}

/**
 * 实体类型映射
 */
const EntityTypes = {
    'PER': { name: '人名', cssClass: 'entity-per' },
    'ORG': { name: '组织', cssClass: 'entity-org' },
    'LOC': { name: '地点', cssClass: 'entity-loc' },
    'GPE': { name: '地理政治实体', cssClass: 'entity-gpe' }
};

/**
 * 获取实体类型信息
 */
function getEntityTypeInfo(type) {
    return EntityTypes[type] || { name: type, cssClass: 'entity-per' };
}

// ============================================================
// API 调用
// ============================================================

/**
 * 调用 NER 预测接口
 */
async function callNerPredict(text) {
    const response = await fetch('/api/ner/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ text })
    });

    const data = await response.json();

    if (!data.success) {
        throw new Error(data.error || '预测失败');
    }

    return data.data;
}

/**
 * 调用批量 NER 预测接口
 */
async function callNerBatch(texts) {
    const response = await fetch('/api/ner/batch', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ texts })
    });

    const data = await response.json();

    if (!data.success) {
        throw new Error(data.error || '批量预测失败');
    }

    return data.data;
}

/**
 * 上传文件
 */
async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch('/api/file/upload', {
        method: 'POST',
        body: formData
    });

    const data = await response.json();

    if (!data.success) {
        throw new Error(data.error || '文件上传失败');
    }

    return data;
}

/**
 * 导出结果
 */
async function exportResult(format, result) {
    const response = await fetch(`/api/export/${format}`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ result })
    });

    const data = await response.json();

    if (!data.success) {
        throw new Error(data.error || '导出失败');
    }

    return data;
}

// ============================================================
// 结果渲染
// ============================================================

/**
 * 渲染带实体标注的文本
 */
function renderResultText(result) {
    const text = result.text;
    const entities = result.entities || [];

    if (entities.length === 0) {
        return `<div class="result-text">${escapeHtml(text)}</div>`;
    }

    // 按起始位置排序实体
    const sortedEntities = [...entities].sort((a, b) => a.start - b.start);

    let html = '<div class="result-text">';
    let lastIndex = 0;

    for (const entity of sortedEntities) {
        const start = entity.start || 0;
        const end = entity.end || start;
        const type = entity.type || 'UNKNOWN';
        const typeInfo = getEntityTypeInfo(type);

        // 添加实体前的文本
        if (start > lastIndex) {
            html += escapeHtml(text.substring(lastIndex, start));
        }

        // 添加带标注的实体
        const entityText = escapeHtml(entity.text);
        const labelHtml = `<span class="entity-label">${type}</span>`;
        html += `<span class="entity ${typeInfo.cssClass}" data-entity='${JSON.stringify(entity).replace(/'/g, "\\'")}'>${entityText}${labelHtml}</span>`;

        lastIndex = end;
    }

    // 添加剩余文本
    if (lastIndex < text.length) {
        html += escapeHtml(text.substring(lastIndex));
    }

    html += '</div>';
    return html;
}

/**
 * HTML 转义
 */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * 更新统计信息
 */
function updateStatistics(results) {
    // 支持单条和批量结果
    const resultArray = Array.isArray(results) ? results : [results];

    // 计算总数
    let totalEntities = 0;
    const typeStats = {
        'PER': 0,
        'LOC': 0,
        'ORG': 0,
        'GPE': 0
    };

    for (const result of resultArray) {
        const entities = result.entities || [];
        totalEntities += entities.length;

        for (const entity of entities) {
            const type = entity.type;
            if (typeStats.hasOwnProperty(type)) {
                typeStats[type]++;
            }
        }
    }

    // 更新卡片
    Elements.totalEntities.textContent = totalEntities;
    Elements.docCount.textContent = resultArray.length;

    // 更新柱状图
    renderBarChart(typeStats, totalEntities);

    // 更新实体列表
    const allEntities = resultArray.flatMap(r => r.entities || []);
    renderEntityList(allEntities);
}

/**
 * 渲染柱状图
 */
function renderBarChart(typeStats, total) {
    if (total === 0) {
        Elements.barChart.innerHTML = '<div class="chart-placeholder"><span>暂无数据</span></div>';
        return;
    }

    const maxCount = Math.max(...Object.values(typeStats), 1);

    let html = '';

    for (const [type, count] of Object.entries(typeStats)) {
        if (count > 0) {
            const percentage = (count / maxCount) * 100;
            const typeInfo = getEntityTypeInfo(type);

            html += `
                <div class="bar-item">
                    <span class="bar-label">${typeInfo.name}</span>
                    <div class="bar-container">
                        <div class="bar-fill ${type.toLowerCase()}" style="width: ${percentage}%">
                            ${count}
                        </div>
                    </div>
                </div>
            `;
        }
    }

    Elements.barChart.innerHTML = html || '<div class="chart-placeholder"><span>暂无数据</span></div>';
}

/**
 * 渲染实体列表
 */
function renderEntityList(entities, filter = 'ALL') {
    // 过滤实体
    const filtered = filter === 'ALL'
        ? entities
        : entities.filter(e => e.type === filter);

    if (filtered.length === 0) {
        Elements.entityList.innerHTML = '<div class="empty-list"><span>暂无实体</span></div>';
        return;
    }

    // 按类型分组排序
    const sorted = [...filtered].sort((a, b) => {
        if (a.type !== b.type) {
            return a.type.localeCompare(b.type);
        }
        return a.start - b.start;
    });

    let html = '';

    for (const entity of sorted) {
        const typeInfo = getEntityTypeInfo(entity.type);

        html += `
            <div class="entity-list-item" data-entity='${JSON.stringify(entity).replace(/'/g, "\\'")}'>
                <span class="entity-type-badge ${typeInfo.cssClass.replace('entity-', '')}">${typeInfo.name}</span>
                <span class="entity-text" title="${escapeHtml(entity.text)}">${escapeHtml(entity.text)}</span>
            </div>
        `;
    }

    Elements.entityList.innerHTML = html;

    // 绑定点击事件
    Elements.entityList.querySelectorAll('.entity-list-item').forEach(item => {
        item.addEventListener('click', () => {
            const entity = JSON.parse(item.dataset.entity);
            highlightEntity(entity);
        });
    });
}

/**
 * 高亮指定实体
 */
function highlightEntity(entity) {
    // 在结果显示区高亮
    const entities = Elements.resultDisplay.querySelectorAll('.entity');
    entities.forEach(el => {
        const elEntity = JSON.parse(el.dataset.entity || '{}');
        if (elEntity.text === entity.text && elEntity.type === entity.type) {
            el.scrollIntoView({ behavior: 'smooth', block: 'center' });
            el.style.outline = '2px solid var(--primary-color)';
            setTimeout(() => {
                el.style.outline = '';
            }, 1500);
        }
    });
}

/**
 * 处理单条分析
 */
async function handleAnalyze() {
    console.log('handleAnalyze called');
    const text = Elements.textInput.value.trim();
    console.log('Input text:', text);

    if (!text) {
        Elements.textInput.classList.add('flash-error');
        setTimeout(() => Elements.textInput.classList.remove('flash-error'), 1000);
        showToast('请输入待分析的文本', 'warning');
        return;
    }

    setLoading(true);
    setButtonsDisabled(true);

    try {
        console.log('Calling API...');
        const result = await callNerPredict(text);
        console.log('API result:', result);
        AppState.currentResult = result;

        // 渲染结果
        Elements.resultDisplay.innerHTML = renderResultText(result);

        // 更新统计
        updateStatistics(result);

        // 绑定实体交互事件
        bindEntityEvents();

        showToast(`分析完成，发现 ${result.entities.length} 个实体`, 'success');

    } catch (error) {
        console.error('分析失败:', error);
        showToast(error.message || '分析失败，请重试', 'error');
    } finally {
        setLoading(false);
        setButtonsDisabled(false);
    }
}

/**
 * 处理批量分析
 */
async function handleBatchProcess() {
    if (AppState.uploadedTexts.length === 0) {
        showToast('请先上传文件', 'warning');
        return;
    }

    setLoading(true);
    setButtonsDisabled(true);

    try {
        const data = await callNerBatch(AppState.uploadedTexts);
        AppState.batchResults = data.results;

        // 合并所有结果
        const allEntities = data.results.flatMap(r => r.entities || []);

        // 显示第一条作为预览
        if (data.results.length > 0) {
            AppState.currentResult = data.results[0];
            Elements.resultDisplay.innerHTML = `
                <div style="margin-bottom: 16px; padding: 12px; background: var(--bg-tertiary); border-radius: 8px;">
                    <strong>批量分析结果预览</strong> - 共 ${data.total} 条文档，${data.total_entities} 个实体
                </div>
                ${renderResultText(data.results[0])}
            `;
        }

        // 更新统计
        updateStatistics(data.results);

        // 绑定实体交互事件
        bindEntityEvents();

        showToast(`批量分析完成，共处理 ${data.total} 条文档`, 'success');

    } catch (error) {
        console.error('批量分析失败:', error);
        showToast(error.message || '批量分析失败，请重试', 'error');
    } finally {
        setLoading(false);
        setButtonsDisabled(false);
    }
}

// ============================================================
// 事件绑定
// ============================================================

/**
 * 绑定实体交互事件
 */
function bindEntityEvents() {
    const entities = Elements.resultDisplay.querySelectorAll('.entity');

    entities.forEach(entity => {
        // 悬停显示提示
        entity.addEventListener('mouseenter', (e) => {
            showEntityTooltip(e, entity);
        });

        entity.addEventListener('mouseleave', () => {
            Elements.entityTooltip.style.display = 'none';
        });

        // 点击联动统计区
        entity.addEventListener('click', () => {
            const entityData = JSON.parse(entity.dataset.entity);
            const filter = entityData.type;
            Elements.entityFilter.value = filter;
            renderEntityList(
                AppState.batchResults?.flatMap(r => r.entities || []) ||
                (AppState.currentResult?.entities || []),
                filter
            );
        });

        // 右键菜单
        entity.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            showContextMenu(e, JSON.parse(entity.dataset.entity));
        });
    });
}

/**
 * 显示实体提示框
 */
function showEntityTooltip(e, entityEl) {
    const entity = JSON.parse(entityEl.dataset.entity);
    const typeInfo = getEntityTypeInfo(entity.type);

    document.getElementById('tooltipType').textContent = typeInfo.name;
    document.getElementById('tooltipText').textContent = entity.text;
    document.getElementById('tooltipConfidence').textContent = entity.confidence
        ? `置信度: ${(entity.confidence * 100).toFixed(1)}%`
        : '';

    const tooltip = Elements.entityTooltip;
    tooltip.style.display = 'block';

    // 计算位置
    const rect = entityEl.getBoundingClientRect();
    tooltip.style.left = `${rect.left}px`;
    tooltip.style.top = `${rect.bottom + 8}px`;

    // 边界检测
    const tooltipRect = tooltip.getBoundingClientRect();
    if (tooltipRect.right > window.innerWidth) {
        tooltip.style.left = `${window.innerWidth - tooltipRect.width - 10}px`;
    }
    if (tooltipRect.bottom > window.innerHeight) {
        tooltip.style.top = `${rect.top - tooltipRect.height - 8}px`;
    }
}

/**
 * 显示右键菜单
 */
function showContextMenu(e, entity) {
    AppState.selectedEntity = entity;

    const menu = Elements.contextMenu;
    menu.style.display = 'block';
    menu.style.left = `${e.clientX}px`;
    menu.style.top = `${e.clientY}px`;

    // 边界检测
    const menuRect = menu.getBoundingClientRect();
    if (menuRect.right > window.innerWidth) {
        menu.style.left = `${window.innerWidth - menuRect.width - 10}px`;
    }
    if (menuRect.bottom > window.innerHeight) {
        menu.style.top = `${window.innerHeight - menuRect.height - 10}px`;
    }
}

/**
 * 隐藏右键菜单
 */
function hideContextMenu() {
    Elements.contextMenu.style.display = 'none';
    AppState.selectedEntity = null;
}

// ============================================================
// 导出功能
// ============================================================

/**
 * 导出为指定格式
 */
async function handleExport(format) {
    const result = AppState.currentResult;

    if (!result) {
        showToast('请先进行分析', 'warning');
        return;
    }

    try {
        const data = await exportResult(format, result);

        // 创建下载
        const blob = new Blob([data.content], { type: data.mimetype });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);

        showToast(`已导出为 ${format.toUpperCase()} 格式`, 'success');

    } catch (error) {
        console.error('导出失败:', error);
        showToast(error.message || '导出失败', 'error');
    }
}

// ============================================================
// 文件处理
// ============================================================

/**
 * 处理文件上传
 */
async function handleFileUpload(file) {
    try {
        const data = await uploadFile(file);

        AppState.uploadedTexts = data.texts;

        // 更新 UI
        Elements.fileUploadArea.querySelector('.file-upload-content').style.display = 'none';
        Elements.fileSelected.style.display = 'block';
        Elements.fileName.textContent = file.name;
        Elements.fileTextCount.textContent = `解析到 ${data.count} 条文本`;
        Elements.batchProcessBtn.style.display = 'block';

        showToast(`文件上传成功，解析到 ${data.count} 条文本`, 'success');

    } catch (error) {
        console.error('文件上传失败:', error);
        Elements.fileUploadArea.classList.add('shake');
        setTimeout(() => Elements.fileUploadArea.classList.remove('shake'), 500);
        showToast(error.message || '文件上传失败', 'error');
    }
}

// ============================================================
// 初始化
// ============================================================

function init() {
    // 文本输入字数统计
    Elements.textInput.addEventListener('input', () => {
        const count = Elements.textInput.value.length;
        Elements.charCount.textContent = count;

        if (count > 0) {
            Elements.charCount.parentElement.style.color = 'var(--text-primary)';
        } else {
            Elements.charCount.parentElement.style.color = 'var(--text-muted)';
        }
    });

    // 分析按钮
    Elements.analyzeBtn.addEventListener('click', handleAnalyze);

    // 清空按钮
    Elements.clearBtn.addEventListener('click', () => {
        Elements.textInput.value = '';
        Elements.charCount.textContent = '0';
        Elements.resultDisplay.innerHTML = `
            <div class="placeholder-text">
                <i class="fas fa-lightbulb fa-3x"></i>
                <p>请输入文本或上传文件</p>
                <span>系统将自动识别文本中的实体信息</span>
            </div>
        `;
        Elements.totalEntities.textContent = '0';
        Elements.docCount.textContent = '0';
        Elements.barChart.innerHTML = '<div class="chart-placeholder"><span>暂无数据</span></div>';
        Elements.entityList.innerHTML = '<div class="empty-list"><span>暂无实体</span></div>';
        AppState.currentResult = null;
        AppState.batchResults = [];
        setButtonsDisabled(true);
    });

    // 批量处理按钮
    Elements.batchProcessBtn.addEventListener('click', handleBatchProcess);

    // 文件上传
    Elements.fileUploadArea.addEventListener('click', () => {
        Elements.fileInput.click();
    });

    Elements.fileUploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        Elements.fileUploadArea.classList.add('dragover');
    });

    Elements.fileUploadArea.addEventListener('dragleave', () => {
        Elements.fileUploadArea.classList.remove('dragover');
    });

    Elements.fileUploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        Elements.fileUploadArea.classList.remove('dragover');

        const file = e.dataTransfer.files[0];
        if (file) {
            handleFileUpload(file);
        }
    });

    Elements.fileInput.addEventListener('change', () => {
        const file = Elements.fileInput.files[0];
        if (file) {
            handleFileUpload(file);
        }
    });

    // 导出按钮
    Elements.exportJson.addEventListener('click', () => handleExport('json'));
    Elements.exportCsv.addEventListener('click', () => handleExport('csv'));
    Elements.exportText.addEventListener('click', () => handleExport('text'));

    // 复制结果按钮
    Elements.copyResultBtn.addEventListener('click', () => {
        if (AppState.currentResult) {
            const text = AppState.currentResult.text;
            navigator.clipboard.writeText(text).then(() => {
                showToast('已复制到剪贴板', 'success');
            }).catch(() => {
                showToast('复制失败', 'error');
            });
        }
    });

    // 实体筛选
    Elements.entityFilter.addEventListener('change', () => {
        const filter = Elements.entityFilter.value;
        const allEntities = AppState.batchResults?.flatMap(r => r.entities || []) ||
            (AppState.currentResult?.entities || []);
        renderEntityList(allEntities, filter);
    });

    // 右键菜单操作
    Elements.contextMenu.querySelectorAll('.menu-item').forEach(item => {
        item.addEventListener('click', () => {
            const action = item.dataset.action;

            if (action === 'copy' && AppState.selectedEntity) {
                navigator.clipboard.writeText(AppState.selectedEntity.text).then(() => {
                    showToast('已复制到剪贴板', 'success');
                });
            }

            hideContextMenu();
        });
    });

    // 全局点击隐藏右键菜单
    document.addEventListener('click', (e) => {
        if (!Elements.contextMenu.contains(e.target)) {
            hideContextMenu();
        }
    });

    // 键盘快捷键
    document.addEventListener('keydown', (e) => {
        // Ctrl+Enter 分析
        if (e.ctrlKey && e.key === 'Enter') {
            handleAnalyze();
        }
        // Escape 关闭菜单
        if (e.key === 'Escape') {
            hideContextMenu();
        }
    });

    // 初始化按钮状态 - 分析按钮默认可用
    Elements.analyzeBtn.disabled = false;
    Elements.exportJson.disabled = true;
    Elements.exportCsv.disabled = true;
    Elements.exportText.disabled = true;
    Elements.copyResultBtn.disabled = true;
    Elements.batchProcessBtn.disabled = true;

    // 初始提示
    showToast('系统已就绪，请输入文本或上传文件', 'info', 2000);
}

// DOM 加载完成后初始化
document.addEventListener('DOMContentLoaded', init);
