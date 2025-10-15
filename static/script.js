// Knowledge-Base Search Engine Frontend JavaScript

// Global variables
let selectedFiles = [];
const API_BASE = ''; // Same domain as the frontend

// DOM Elements
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const uploadBtn = document.getElementById('uploadBtn');
const queryBtn = document.getElementById('queryBtn');
const loadingOverlay = document.getElementById('loadingOverlay');

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    loadStats(); // Load stats on page load
});

// Event Listeners
function initializeEventListeners() {
    // File input change
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    uploadArea.addEventListener('click', () => fileInput.click());
    
    // Enter key for query
    document.getElementById('question').addEventListener('keypress', function(e) {
        if (e.key === 'Enter' && e.ctrlKey) {
            askQuestion();
        }
    });
}

// File handling functions
function handleFileSelect(event) {
    selectedFiles = Array.from(event.target.files);
    updateUploadArea();
}

function handleDragOver(event) {
    event.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
    selectedFiles = Array.from(event.dataTransfer.files).filter(file => 
        file.type === 'application/pdf' || file.type === 'text/plain'
    );
    updateUploadArea();
}

function updateUploadArea() {
    const uploadContent = uploadArea.querySelector('.upload-content');
    
    if (selectedFiles.length === 0) {
        uploadContent.innerHTML = `
            <i class="fas fa-cloud-upload-alt"></i>
            <p>Drag and drop PDF or TXT files here, or click to browse</p>
            <button type="button" class="btn btn-secondary" onclick="document.getElementById('fileInput').click()">
                Choose Files
            </button>
        `;
    } else {
        const fileList = selectedFiles.map(file => `
            <div class="file-item">
                <i class="fas fa-file-${file.type === 'application/pdf' ? 'pdf' : 'alt'}"></i>
                <span>${file.name}</span>
                <small>(${(file.size / 1024 / 1024).toFixed(2)} MB)</small>
            </div>
        `).join('');
        
        uploadContent.innerHTML = `
            <i class="fas fa-check-circle" style="color: #48bb78;"></i>
            <p><strong>${selectedFiles.length}</strong> file(s) selected:</p>
            <div class="file-list">${fileList}</div>
            <button type="button" class="btn btn-secondary" onclick="document.getElementById('fileInput').click()">
                Change Files
            </button>
        `;
    }
}

// Upload documents
async function uploadDocuments() {
    if (selectedFiles.length === 0) {
        showResult('uploadResults', 'Please select at least one file to upload.', 'error');
        return;
    }
    
    const chunkSize = document.getElementById('chunkSize').value;
    const chunkOverlap = document.getElementById('chunkOverlap').value;
    
    showLoading(true);
    
    try {
        const formData = new FormData();
        
        // Add files
        selectedFiles.forEach(file => {
            formData.append('files', file);
        });
        
        // Add parameters
        formData.append('chunk_size', chunkSize);
        formData.append('chunk_overlap', chunkOverlap);
        
        const response = await fetch('/ingest', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok) {
            showUploadResults(result);
            selectedFiles = []; // Clear selected files
            updateUploadArea();
            loadStats(); // Refresh stats
        } else {
            showResult('uploadResults', `Upload failed: ${result.detail || 'Unknown error'}`, 'error');
        }
        
    } catch (error) {
        console.error('Upload error:', error);
        showResult('uploadResults', `Upload failed: ${error.message}`, 'error');
    } finally {
        showLoading(false);
    }
}

function showUploadResults(result) {
    const resultsDiv = document.getElementById('uploadResults');
    
    let html = '<h3>Upload Results:</h3>';
    
    result.results.forEach(fileResult => {
        const statusClass = fileResult.status === 'success' ? 'success' : 'error';
        const icon = fileResult.status === 'success' ? 'fa-check-circle' : 'fa-exclamation-triangle';
        
        html += `
            <div class="result-item ${statusClass}">
                <h4><i class="fas ${icon}"></i> ${fileResult.filename}</h4>
                <p><strong>Status:</strong> ${fileResult.status}</p>
                ${fileResult.chunks_created ? `<p><strong>Chunks created:</strong> ${fileResult.chunks_created}</p>` : ''}
                ${fileResult.total_tokens ? `<p><strong>Total tokens:</strong> ${fileResult.total_tokens}</p>` : ''}
                ${fileResult.reason ? `<p><strong>Reason:</strong> ${fileResult.reason}</p>` : ''}
            </div>
        `;
    });
    
    resultsDiv.innerHTML = html;
    resultsDiv.classList.add('show', 'success-animation');
}

// Ask question
async function askQuestion() {
    const question = document.getElementById('question').value.trim();
    const topK = document.getElementById('topK').value;
    
    if (!question) {
        showResult('queryResults', 'Please enter a question.', 'error');
        return;
    }
    
    showLoading(true);
    
    try {
        const formData = new FormData();
        formData.append('question', question);
        formData.append('top_k', topK);
        
        const response = await fetch('/query', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok) {
            showQueryResults(result);
        } else {
            showResult('queryResults', `Query failed: ${result.detail || 'Unknown error'}`, 'error');
        }
        
    } catch (error) {
        console.error('Query error:', error);
        showResult('queryResults', `Query failed: ${error.message}`, 'error');
    } finally {
        showLoading(false);
    }
}

function showQueryResults(result) {
    const resultsDiv = document.getElementById('queryResults');
    
    let html = `
        <div class="query-response">
            <h3><i class="fas fa-robot"></i> Answer:</h3>
            <div class="answer-box">
                <p>${result.answer}</p>
            </div>
            
            <h3><i class="fas fa-book"></i> Sources (${result.sources.length}):</h3>
            <div class="sources-list">
    `;
    
    result.sources.forEach((source, index) => {
        html += `
            <div class="result-item">
                <h4>Source ${index + 1}: ${source.source_file}</h4>
                <p class="similarity">Similarity Score: ${(source.similarity_score * 100).toFixed(1)}%</p>
                ${source.preview ? `<div class="preview">${source.preview}</div>` : ''}
            </div>
        `;
    });
    
    html += `
            </div>
        </div>
    `;
    
    resultsDiv.innerHTML = html;
    resultsDiv.classList.add('show', 'success-animation');
}

// Load statistics
async function loadStats() {
    try {
        const response = await fetch('/stats');
        const stats = await response.json();
        
        if (response.ok) {
            showStats(stats);
        } else {
            showResult('statsResults', 'Failed to load statistics.', 'error');
        }
        
    } catch (error) {
        console.error('Stats error:', error);
        showResult('statsResults', `Failed to load statistics: ${error.message}`, 'error');
    }
}

function showStats(stats) {
    const resultsDiv = document.getElementById('statsResults');
    
    const html = `
        <div class="stats-grid">
            <div class="stat-card">
                <h3>${stats.total_chunks}</h3>
                <p>Total Chunks</p>
            </div>
            <div class="stat-card">
                <h3>${stats.total_vectors}</h3>
                <p>Total Vectors</p>
            </div>
            <div class="stat-card">
                <h3>${stats.embedding_dimension}</h3>
                <p>Embedding Dimension</p>
            </div>
            <div class="stat-card">
                <h3>${stats.total_words}</h3>
                <p>Total Words</p>
            </div>
        </div>
        
        <div class="model-info">
            <h4><i class="fas fa-cog"></i> Model Information:</h4>
            <p><strong>Provider:</strong> ${stats.model_info.provider}</p>
            <p><strong>Model:</strong> ${stats.model_info.model_name}</p>
            <p><strong>Embedding Dimension:</strong> ${stats.model_info.embedding_dimension}</p>
        </div>
        
        ${Object.keys(stats.documents).length > 0 ? `
            <div class="documents-info">
                <h4><i class="fas fa-file-alt"></i> Documents:</h4>
                <ul>
                    ${Object.entries(stats.documents).map(([filename, info]) => `
                        <li><strong>${filename}</strong>: ${info.chunks} chunks, ${info.words} words</li>
                    `).join('')}
                </ul>
            </div>
        ` : '<p><em>No documents uploaded yet.</em></p>'}
    `;
    
    resultsDiv.innerHTML = html;
    resultsDiv.classList.add('show');
}

// Utility functions
function showResult(elementId, message, type) {
    const element = document.getElementById(elementId);
    element.innerHTML = `<div class="result-item ${type}"><p>${message}</p></div>`;
    element.classList.add('show');
    
    if (type === 'error') {
        element.classList.add('error-shake');
        setTimeout(() => element.classList.remove('error-shake'), 500);
    }
}

function showLoading(show) {
    if (show) {
        loadingOverlay.classList.add('show');
    } else {
        loadingOverlay.classList.remove('show');
    }
}

// Add some CSS for the file list
const style = document.createElement('style');
style.textContent = `
    .file-list {
        margin: 15px 0;
        text-align: left;
        max-height: 200px;
        overflow-y: auto;
    }
    
    .file-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px;
        background: #f7fafc;
        margin: 5px 0;
        border-radius: 5px;
        border: 1px solid #e2e8f0;
    }
    
    .file-item i {
        color: #667eea;
        width: 20px;
    }
    
    .file-item span {
        flex: 1;
        font-weight: 600;
        color: #2d3748;
    }
    
    .file-item small {
        color: #718096;
        font-size: 0.8rem;
    }
    
    .answer-box {
        background: #f0fff4;
        border: 2px solid #68d391;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        font-size: 1.1rem;
        line-height: 1.6;
    }
    
    .answer-box p {
        margin: 0;
        color: #22543d;
    }
    
    .sources-list {
        max-height: 400px;
        overflow-y: auto;
        margin-top: 15px;
    }
    
    .model-info, .documents-info {
        margin-top: 20px;
        padding: 15px;
        background: #f7fafc;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
    }
    
    .model-info h4, .documents-info h4 {
        color: #4a5568;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    .model-info p, .documents-info p {
        margin: 5px 0;
        color: #2d3748;
    }
    
    .documents-info ul {
        margin: 10px 0;
        padding-left: 20px;
    }
    
    .documents-info li {
        margin: 5px 0;
        color: #4a5568;
    }
`;
document.head.appendChild(style);
