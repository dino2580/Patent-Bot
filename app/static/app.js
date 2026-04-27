/**
 * Antigravity Patent Intelligence - Premium Frontend Logic
 * Features: SSE Streaming, Evidence Inspector, Multi-column Layout
 */

const DEMO_QUESTION_GROUPS = [
    {
        title: 'Reaction & Context',
        questions: [
            { text: 'What reaction(s) are described in the patent?', category: 'Fact Lookup' },
            { text: 'What are the reactants and products?', category: 'Fact Lookup' },
            { text: 'What are the main and side reactions?', category: 'Fact Lookup' },
            { text: 'What is the application of the process?', category: 'Fact Lookup' },
            { text: 'What phase is the reaction conducted in?', category: 'Fact Lookup' },
            { text: 'Is the reaction exothermic or endothermic?', category: 'Fact Lookup' },
        ],
    },
    {
        title: 'Catalyst Identification',
        questions: [
            { text: 'What catalysts are used?', category: 'Fact Lookup' },
            { text: 'Which processes use each catalyst?', category: 'Fact Lookup' },
            { text: 'What type of catalyst is used?', category: 'Definition / Explanation' },
            { text: 'Are multiple catalysts used?', category: 'Comparison' },
        ],
    },
    {
        title: 'Catalyst Composition',
        questions: [
            { text: 'What is the chemical composition?', category: 'Structured Extraction' },
            { text: 'What is the primary active material?', category: 'Structured Extraction' },
            { text: 'What elements are present?', category: 'Structured Extraction' },
            { text: 'Are composition ratios specified?', category: 'Structured Extraction' },
            { text: 'What is the metal loading (wt%)?', category: 'Structured Extraction' },
            { text: 'What are ratios between metals?', category: 'Structured Extraction' },
            { text: 'Are multiple compositions tested?', category: 'Comparison' },
            { text: 'Which composition performs best?', category: 'Comparison' },
        ],
    },
    {
        title: 'Promoters / Additives',
        questions: [
            { text: 'Are promoters or dopants used?', category: 'Fact Lookup' },
            { text: 'What elements act as promoters?', category: 'Structured Extraction' },
            { text: 'What is their concentration?', category: 'Structured Extraction' },
            { text: 'What role do promoters play?', category: 'Definition / Explanation' },
            { text: 'Are modifiers used?', category: 'Fact Lookup' },
            { text: 'Are impurities discussed?', category: 'Fact Lookup' },
        ],
    },
    {
        title: 'Support & Materials',
        questions: [
            { text: 'What support materials are used?', category: 'Fact Lookup' },
            { text: 'Is the catalyst supported?', category: 'Fact Lookup' },
            { text: 'Is the support modified?', category: 'Fact Lookup' },
            { text: 'What materials are used for modification?', category: 'Structured Extraction' },
            { text: 'What is the purpose of the support?', category: 'Definition / Explanation' },
            { text: 'How does support affect performance?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Structure & Properties',
        questions: [
            { text: 'What is the physical form?', category: 'Structured Extraction' },
            { text: 'How is catalyst incorporated?', category: 'Structured Extraction' },
            { text: 'What is the particle size?', category: 'Structured Extraction' },
            { text: 'What is the surface area?', category: 'Structured Extraction' },
            { text: 'What is the pore size?', category: 'Structured Extraction' },
            { text: 'What is morphology?', category: 'Structured Extraction' },
            { text: 'What is oxidation state?', category: 'Structured Extraction' },
            { text: 'Are characterization methods mentioned?', category: 'Structured Extraction' },
        ],
    },
    {
        title: 'Preparation & Activation',
        questions: [
            { text: 'How is the catalyst prepared?', category: 'Procedural / How-to' },
            { text: 'What precursor materials are used?', category: 'Fact Lookup' },
            { text: 'What synthesis method is used?', category: 'Procedural / How-to' },
            { text: 'What solvents are used?', category: 'Structured Extraction' },
            { text: 'What drying conditions are used?', category: 'Structured Extraction' },
            { text: 'What calcination conditions?', category: 'Structured Extraction' },
            { text: 'What activation steps are used?', category: 'Procedural / How-to' },
            { text: 'Does preparation affect performance?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Reaction Conditions',
        questions: [
            { text: 'What is the reaction temperature?', category: 'Structured Extraction' },
            { text: 'What is the pressure?', category: 'Structured Extraction' },
            { text: 'What is the feed composition?', category: 'Structured Extraction' },
            { text: 'What is reactant ratio?', category: 'Structured Extraction' },
            { text: 'What is space velocity?', category: 'Structured Extraction' },
            { text: 'What is residence time?', category: 'Structured Extraction' },
            { text: 'Are diluents used?', category: 'Fact Lookup' },
            { text: 'Are multiple conditions tested?', category: 'Comparison' },
        ],
    },
    {
        title: 'Reactor & Process Design',
        questions: [
            { text: 'What type of reactor is used?', category: 'Fact Lookup' },
            { text: 'How is catalyst placed?', category: 'Structured Extraction' },
            { text: 'Is process batch or continuous?', category: 'Fact Lookup' },
            { text: 'Is heat exchange integrated?', category: 'Fact Lookup' },
            { text: 'Are multiple reactors used?', category: 'Comparison' },
            { text: 'Is gas recycling used?', category: 'Fact Lookup' },
            { text: 'What is recycle ratio?', category: 'Structured Extraction' },
            { text: 'Are separation units described?', category: 'Fact Lookup' },
        ],
    },
    {
        title: 'Performance Metrics',
        questions: [
            { text: 'What is conversion (%)?', category: 'Structured Extraction' },
            { text: 'What is selectivity (%)?', category: 'Structured Extraction' },
            { text: 'What is yield (%)?', category: 'Structured Extraction' },
            { text: 'What is productivity?', category: 'Structured Extraction' },
            { text: 'What is product distribution?', category: 'Structured Extraction' },
            { text: 'What is undesired selectivity?', category: 'Structured Extraction' },
            { text: 'Which catalyst performs best?', category: 'Comparison' },
            { text: 'Are results compared?', category: 'Comparison' },
        ],
    },
    {
        title: 'Composition-Performance',
        questions: [
            { text: 'How does composition affect activity?', category: 'Multi-Document Synthesis' },
            { text: 'How does composition affect selectivity?', category: 'Multi-Document Synthesis' },
            { text: 'How does composition affect stability?', category: 'Multi-Document Synthesis' },
            { text: 'Are compositions linked to performance?', category: 'Multi-Document Synthesis' },
            { text: 'Are trends discussed?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Stability & Deactivation',
        questions: [
            { text: 'How stable is the catalyst?', category: 'Fact Lookup' },
            { text: 'What is lifetime?', category: 'Structured Extraction' },
            { text: 'What is deactivation rate?', category: 'Structured Extraction' },
            { text: 'What causes deactivation?', category: 'Multi-Document Synthesis' },
            { text: 'Are long-term experiments reported?', category: 'Fact Lookup' },
        ],
    },
    {
        title: 'Regeneration & Reuse',
        questions: [
            { text: 'Can catalyst be regenerated?', category: 'Fact Lookup' },
            { text: 'How is regeneration performed?', category: 'Procedural / How-to' },
            { text: 'Does regeneration restore performance?', category: 'Multi-Document Synthesis' },
            { text: 'Can catalyst be reused?', category: 'Fact Lookup' },
        ],
    },
    {
        title: 'Optimization & Trade-offs',
        questions: [
            { text: 'What are optimal conditions?', category: 'Rule / Decision Support' },
            { text: 'Are trade-offs discussed?', category: 'Rule / Decision Support' },
            { text: 'Are multiple operating windows provided?', category: 'Comparison' },
            { text: 'What parameters affect performance?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Cost & Practical',
        questions: [
            { text: 'Are noble metals used?', category: 'Fact Lookup' },
            { text: 'Are low-cost alternatives suggested?', category: 'Rule / Decision Support' },
            { text: 'Is cost discussed?', category: 'Fact Lookup' },
            { text: 'Is synthesis complexity discussed?', category: 'Multi-Document Synthesis' },
            { text: 'Is industrial feasibility mentioned?', category: 'Rule / Decision Support' },
        ],
    },
    {
        title: 'Process Integration',
        questions: [
            { text: 'How is catalyst integrated?', category: 'Fact Lookup' },
            { text: 'How does reactor design affect behavior?', category: 'Multi-Document Synthesis' },
            { text: 'Are upstream/downstream interactions discussed?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Cross-Patent Comparison',
        questions: [
            { text: 'How do catalysts differ?', category: 'Comparison' },
            { text: 'What similarities exist?', category: 'Comparison' },
            { text: 'Which are more advanced?', category: 'Comparison' },
            { text: 'Which show better performance?', category: 'Comparison' },
        ],
    },
    {
        title: 'Limitations & Gaps',
        questions: [
            { text: 'What limitations are mentioned?', category: 'Multi-Document Synthesis' },
            { text: 'What challenges exist?', category: 'Multi-Document Synthesis' },
            { text: 'Are there trade-offs?', category: 'Rule / Decision Support' },
            { text: 'What information is missing or unclear?', category: 'Multi-Document Synthesis' },
            { text: 'Are any catalysts mentioned but not fully described?', category: 'Multi-Document Synthesis' },
        ],
    },
    {
        title: 'Advanced Reasoning',
        questions: [
            { text: 'Which catalyst is best overall and why?', category: 'Rule / Decision Support' },
            { text: 'What conditions maximize performance?', category: 'Rule / Decision Support' },
            { text: 'What is the best cost-performance trade-off?', category: 'Rule / Decision Support' },
            { text: 'Which catalyst works best under constraints?', category: 'Rule / Decision Support' },
            { text: 'How does catalyst design impact process efficiency?', category: 'Multi-Document Synthesis' },
        ],
    },
];

class PatentBot {
    constructor() {
        this.currentDocId = null;
        this.currentSessionId = null;
        this.currentResponseId = null;
        this.documents = new Map();
        this.documentStatusCache = new Map();
        this.isStreaming = false;
        
        // UI Elements
        this.els = {
            docList: document.getElementById('documents-list'),
            chatMessages: document.getElementById('chat-messages'),
            chatInput: document.getElementById('chat-input'),
            sendBtn: document.getElementById('send-btn'),
            docTitle: document.getElementById('current-doc-title'),
            docStatus: document.getElementById('current-doc-status'),
            inspector: document.getElementById('inspector-panel'),
            evidenceList: document.getElementById('evidence-list'),
            closeInspector: document.getElementById('close-inspector'),
            fileInput: document.getElementById('file-input'),
            dropZone: document.getElementById('upload-dropzone'),
            clearChat: document.getElementById('clear-chat-btn'),
            chatForm: document.getElementById('chat-form'),
            healthIndicator: document.getElementById('health-indicator'),
            summaryKicker: document.getElementById('summary-kicker'),
            summaryTitle: document.getElementById('summary-title'),
            summarySubtitle: document.getElementById('summary-subtitle'),
            summaryMetrics: document.getElementById('summary-metrics'),
            chatStatusBanner: document.getElementById('chat-status-banner'),
            demoQuestionsToggle: document.getElementById('demo-questions-toggle'),
            demoQuestionsPanel: document.getElementById('demo-questions-panel')
        };

        this.typingIndicator = null;
        this.typingIndicatorVisible = false;

        this.init();
    }

    init() {
        this.bindEvents();
        this.renderDemoQuestions();
        this.loadDocuments();
        this.startStatusPoller();
        marked.setOptions({ gfm: true, breaks: true });
    }

    renderDemoQuestions() {
        if (!this.els.demoQuestionsPanel) return;
        this.els.demoQuestionsPanel.innerHTML = DEMO_QUESTION_GROUPS.map((group) => `
            <section class="demo-group">
                <div class="demo-group-title">${this.escapeHtml(group.title)}</div>
                <div class="demo-group-list">
                    ${group.questions.map((question) => `
                        <button
                            class="demo-question-btn"
                            type="button"
                            data-question="${this.escapeHtml(question.text)}"
                            data-category="${this.escapeHtml(question.category)}"
                        >
                            <span class="demo-question-text">${this.escapeHtml(question.text)}</span>
                            <span class="demo-question-category">${this.escapeHtml(question.category)}</span>
                        </button>
                    `).join('')}
                </div>
            </section>
        `).join('');
    }

    async apiFetch(url, options = {}, config = {}) {
        const method = (options.method || 'GET').toUpperCase();
        const allowStatuses = new Set(config.allowStatuses || []);
        console.groupCollapsed(`[API] ${method} ${url}`);
        if (options.body !== undefined) {
            console.log('request', this.describeRequestBody(options.body));
        }
        try {
            const response = await fetch(url, options);
            const payload = await this.readResponsePayload(response);
            console.log('response', {
                ok: response.ok,
                status: response.status,
                statusText: response.statusText,
                body: payload,
            });
            console.groupEnd();
            if (allowStatuses.has(response.status)) {
                return null;
            }
            if (!response.ok && !allowStatuses.has(response.status)) {
                throw this.makeApiError(response, payload);
            }
            return payload;
        } catch (error) {
            console.error('request failed', error);
            console.groupEnd();
            throw error;
        }
    }

    async apiStreamFetch(url, options = {}) {
        const method = (options.method || 'GET').toUpperCase();
        console.groupCollapsed(`[API] ${method} ${url}`);
        if (options.body !== undefined) {
            console.log('request', this.describeRequestBody(options.body));
        }
        try {
            const response = await fetch(url, options);
            console.log('response', {
                ok: response.ok,
                status: response.status,
                statusText: response.statusText,
            });
            console.groupEnd();
            if (!response.ok) {
                const payload = await this.readResponsePayload(response.clone());
                throw this.makeApiError(response, payload);
            }
            return response;
        } catch (error) {
            console.error('request failed', error);
            console.groupEnd();
            throw error;
        }
    }

    async readResponsePayload(response) {
        if (response.status === 204) return null;
        const contentType = response.headers.get('content-type') || '';
        if (contentType.includes('application/json')) {
            try {
                return await response.json();
            } catch (err) {
                return null;
            }
        }
        const text = await response.text();
        if (!text) return null;
        try {
            return JSON.parse(text);
        } catch (err) {
            return text;
        }
    }

    describeRequestBody(body) {
        if (body instanceof FormData) {
            return {
                type: 'FormData',
                fields: Array.from(body.entries()).map(([key, value]) => [
                    key,
                    value instanceof File ? value.name : value,
                ]),
            };
        }
        if (typeof body === 'string') {
            try {
                return { type: 'json', value: JSON.parse(body) };
            } catch (err) {
                return { type: 'text', value: body };
            }
        }
        return body;
    }

    makeApiError(response, payload) {
        const message =
            payload?.detail?.message ||
            payload?.message ||
            `Request failed (${response.status})`;
        const error = new Error(message);
        error.status = response.status;
        error.payload = payload;
        return error;
    }

    bindEvents() {
        // Chat events
        this.els.sendBtn.addEventListener('click', () => this.handleSendMessage());
        this.els.chatForm.addEventListener('submit', (e) => {
            e.preventDefault();
            this.handleSendMessage();
        });
        document.addEventListener('keydown', (e) => {
            if (document.activeElement !== this.els.chatInput) return;
            if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
            e.preventDefault();
            e.stopImmediatePropagation();
            this.handleSendMessage();
        }, true);
        this.els.chatInput.addEventListener('input', () => {
            const hasText = this.els.chatInput.value.trim().length > 0;
            const chatEnabled = this.currentDocId
                ? (this.documents.get(this.currentDocId)?.readiness === 'ready' || this.documents.get(this.currentDocId)?.readiness === 'needs_review')
                : false;
            this.els.sendBtn.disabled = !chatEnabled || !hasText || this.isStreaming;
        });

        // Upload events
        this.els.fileInput.addEventListener('change', (e) => this.handleUpload(e.target.files));
        this.els.dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.els.dropZone.classList.add('active');
        });
        this.els.dropZone.addEventListener('dragleave', () => this.els.dropZone.classList.remove('active'));
        this.els.dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            this.els.dropZone.classList.remove('active');
            this.handleUpload(e.dataTransfer.files);
        });

        // Utility events
        this.els.clearChat.addEventListener('click', () => {
            this.els.chatMessages.innerHTML = '';
            this.currentSessionId = null;
            this.renderWelcomeState();
        });

        document.addEventListener('click', (event) => {
            const button = event.target.closest('.suggest-btn');
            if (!button) return;
            const text = button.textContent.trim();
            if (!text) return;
            this.els.chatInput.value = text;
            this.els.chatInput.dispatchEvent(new Event('input', { bubbles: true }));
            this.els.chatInput.focus();
        });

        if (this.els.demoQuestionsToggle) {
            this.els.demoQuestionsToggle.addEventListener('click', () => {
                const isHidden = this.els.demoQuestionsPanel.classList.toggle('hidden');
                this.els.demoQuestionsToggle.setAttribute('aria-expanded', String(!isHidden));
                this.els.demoQuestionsPanel.setAttribute('aria-hidden', String(isHidden));
            });
        }

        document.addEventListener('click', (event) => {
            const button = event.target.closest('.demo-question-btn');
            if (!button) return;
            const question = button.dataset.question || button.textContent.trim();
            if (!question) return;
            this.sendDemoQuestion(question);
        });

        this.els.closeInspector.addEventListener('click', () => {
            this.els.inspector.classList.toggle('collapsed');
            this.els.closeInspector.textContent = this.els.inspector.classList.contains('collapsed') ? '◂' : '×';
        });
    }

    // --- Document Management ---

    async loadDocuments() {
        try {
            const data = await this.apiFetch('/documents');
            this.renderDocList(data.documents || []);
        } catch (err) {
            this.showToast('Failed to load documents', 'error');
        }
    }

    renderDocList(docs) {
        this.els.docList.innerHTML = '';
        this.documents.clear();
        docs.forEach(doc => {
            this.documents.set(doc.document_id, doc);
            const item = document.createElement('div');
            item.className = `doc-item ${this.currentDocId === doc.document_id ? 'active' : ''}`;
            item.dataset.id = doc.document_id;
            
            const statusClass =
                (doc.workflow_status || doc.readiness) === 'ready'
                    ? 'ready'
                    : (doc.workflow_status || doc.readiness) === 'needs_review'
                        ? 'review'
                        : ((doc.workflow_status || doc.status) === 'processing' ? 'processing' : '');
            const displayStatus =
                (doc.workflow_status || doc.readiness) === 'ready'
                    ? 'Ready'
                    : (doc.workflow_status || doc.readiness) === 'needs_review'
                        ? 'Needs review'
                        : (doc.workflow_status || doc.status);
            
            item.innerHTML = `
                <div class="doc-item-main">
                    <div class="doc-title">${doc.filename}</div>
                    <div class="doc-meta">
                        <span class="dot-status ${statusClass}"></span>
                        <span>${displayStatus}</span>
                    </div>
                </div>
                <div class="doc-item-actions">
                    <button class="doc-delete-btn" type="button" aria-label="Delete document ${doc.filename}">
                        Delete
                    </button>
                </div>
            `;
            
            item.addEventListener('click', () => this.selectDocument(doc.document_id));
            item.querySelector('.doc-delete-btn').addEventListener('click', (event) => {
                event.stopPropagation();
                this.deleteDocument(doc.document_id);
            });
            this.els.docList.appendChild(item);
        });

        if (!this.currentDocId && docs.length > 0) {
            const preferredDoc =
                docs.find((doc) => doc.readiness === 'ready' || doc.readiness === 'needs_review') ||
                docs[0];
            queueMicrotask(() => {
                if (!this.currentDocId && preferredDoc && this.documents.has(preferredDoc.document_id)) {
                    this.selectDocument(preferredDoc.document_id, { resetChat: true });
                }
            });
        }
    }

    resetActiveDocument() {
        this.currentDocId = null;
        this.currentSessionId = null;
        this.currentResponseId = null;
        this.els.docTitle.textContent = 'Select a document to begin';
        this.els.docStatus.textContent = 'OFFLINE';
        this.els.docStatus.className = 'status-badge';
        this.els.chatMessages.innerHTML = '';
        this.renderWelcomeState();
        this.renderEmptyEvidenceState();
    }

    async deleteDocument(docId) {
        const doc = this.documents.get(docId);
        if (!doc) return;
        const confirmed = window.confirm(
            `Delete "${doc.filename}"? This permanently removes the document, chats, and stored files.`,
        );
        if (!confirmed) return;

        try {
            await this.apiFetch(`/documents/${docId}`, { method: 'DELETE' });
            const wasActive = this.currentDocId === docId;
            this.showToast(`Deleted ${doc.filename}`);
            await this.loadDocuments();
            if (wasActive) {
                this.resetActiveDocument();
            } else if (this.currentDocId && !this.documents.has(this.currentDocId)) {
                this.resetActiveDocument();
            }
        } catch (err) {
            this.showToast(`Delete failed for ${doc.filename}`, 'error');
        }
    }

    async selectDocument(docId, options = {}) {
        const doc = this.documents.get(docId);
        if (!doc) return;
        const resetChat = Boolean(options.resetChat);

        this.currentDocId = docId;
        this.currentSessionId = null; // Reset session for new doc
        this.currentResponseId = null;
        this.els.docTitle.textContent = doc.filename;
        const workflowStatus = doc.workflow_status || doc.readiness || doc.status;
        this.els.docStatus.textContent = workflowStatus.toUpperCase();
        this.els.docStatus.className = `status-badge ${workflowStatus}`;
        
        // Highlight in list
        document.querySelectorAll('.doc-item').forEach(el => {
            el.classList.toggle('active', el.dataset.id === docId);
        });

        // Enable input if ready
        const chatEnabled = doc.readiness === 'ready' || doc.readiness === 'needs_review';
        this.els.chatInput.disabled = !chatEnabled;
        this.els.sendBtn.disabled = !chatEnabled || !this.els.chatInput.value.trim();
        this.setChatStatus(
            workflowStatus === 'ready' ? 'ready' : 'review',
            workflowStatus === 'ready'
                ? 'Ready for grounded questions'
                : 'Document is usable, but some pages or stages may need review',
        );
        this.renderDocumentSummary(doc, this.documentStatusCache.get(docId));
        this.renderDocumentShell(doc);

        await this.loadDocumentStatus(docId);
        if (resetChat) {
            await this.resetChatHistory(docId);
        } else {
            await this.restoreSession(docId);
        }
        this.els.chatInput.focus();
    }

    async resetChatHistory(docId) {
        try {
            await this.apiFetch(`/chat/documents/${docId}/session`, { method: 'DELETE' });
        } catch (err) {
            if (err?.status !== 404) {
                this.showToast('Failed to clear previous chat history', 'error');
            }
        }
        this.currentSessionId = null;
        this.currentResponseId = null;
        const doc = this.documents.get(docId);
        if (doc) {
            this.renderDocumentShell(doc);
        }
        this.renderEmptyEvidenceState();
        this.setChatStatus('ready', 'Fresh chat session ready');
    }

    renderDocumentShell(doc) {
        this.els.chatMessages.innerHTML = '';
        const shell = document.createElement('div');
        shell.className = 'document-shell';
        shell.innerHTML = `
            <div class="document-shell-card">
                <div class="shell-kicker">Active document</div>
                <h3>${doc.filename}</h3>
                <p>Use the chat to ask about claims, embodiments, figures, and sections. The inspector will fill with grounded evidence as soon as retrieval completes.</p>
            </div>
        `;
        this.els.chatMessages.appendChild(shell);
    }

    renderWelcomeState() {
        this.currentResponseId = null;
        this.setChatStatus('idle', 'Select a patent to begin');
        const doc = this.currentDocId ? this.documents.get(this.currentDocId) : null;
        if (doc) {
            this.renderDocumentShell(doc);
            this.renderEmptyEvidenceState();
            return;
        }
        if (!this.currentDocId) {
            this.els.chatMessages.innerHTML = `
                <div class="welcome-card">
                    <h2>Grounded Patent Analysis</h2>
                    <p>Ask sophisticated questions about claims, specification, or figures. Evidence is cited directly from the document source.</p>
                    <div class="suggested-queries">
                        <button class="suggest-btn">What are the independent claims?</button>
                        <button class="suggest-btn">Explain Figure 2 in detail.</button>
                        <button class="suggest-btn">Summarize the field of invention.</button>
                    </div>
                </div>
            `;
            this.renderEmptyEvidenceState();
        }
    }

    async loadDocumentStatus(docId) {
        try {
            const status = await this.apiFetch(`/documents/${docId}/status`);
            this.documentStatusCache.set(docId, status);
            this.renderDocumentSummary(this.documents.get(docId), status);
            this.renderStatusDetails(status);
            return status;
        } catch (err) {
            this.setChatStatus('error', 'Unable to load document status');
            return null;
        }
    }

    renderDocumentSummary(doc, status) {
        if (!doc) return;
        const pages = status?.pages?.total ?? doc.page_count ?? '--';
        const claims = status?.parsing?.claims_detected ?? '--';
        const ocr = status?.ocr?.mean_confidence != null
            ? `${Math.round(status.ocr.mean_confidence * 100)}%`
            : '--';
        const chunks = status?.indexing?.chunks_indexed ?? '--';
        const readiness = status?.readiness ?? doc.readiness ?? 'not_ready';
        const workflow = status?.workflow_status ?? doc.workflow_status ?? doc.status ?? 'queued';
        const subtitle = status
            ? `${status.message || 'Status updated'} · ${status.verification?.readiness || readiness}`
            : 'Summary available after status loads.';

        this.els.summaryKicker.textContent = workflow === 'ready' ? 'READY' : workflow === 'needs_review' ? 'NEEDS REVIEW' : workflow.toUpperCase();
        this.els.summaryTitle.textContent = doc.filename;
        this.els.summarySubtitle.textContent = subtitle;

        const values = [pages, claims, ocr, chunks];
        const metricEls = this.els.summaryMetrics.querySelectorAll('.metric-value');
        metricEls.forEach((el, index) => {
            el.textContent = values[index];
        });
        this.els.docStatus.textContent = workflow.toUpperCase();
        this.els.docStatus.className = `status-badge ${workflow}`;
    }

    renderStatusDetails(status) {
        if (!status) return;
        const ocrLow = Array.isArray(status.ocr?.low_confidence_pages)
            ? status.ocr.low_confidence_pages.length
            : 0;
        const readinessText = status.readiness === 'ready'
            ? 'Ready for questions'
            : status.readiness === 'needs_review'
                ? 'Review suggested'
                : 'Not ready';

        this.setChatStatus(
            status.readiness === 'ready' ? 'ready' : 'review',
            `${readinessText} · ${status.parsing?.claims_detected ?? 0} claims detected · ${ocrLow} low-confidence pages`,
        );
    }

    renderEmptyEvidenceState() {
        this.els.evidenceList.innerHTML = `
            <div class="evidence-empty">
                <div class="empty-title">No evidence loaded</div>
                <div class="empty-copy">Ask a question and the inspector will fill with retrieved pages, confidence, and section context.</div>
            </div>
        `;
    }

    escapeHtml(value) {
        return String(value)
            .replaceAll('&', '&amp;')
            .replaceAll('<', '&lt;')
            .replaceAll('>', '&gt;')
            .replaceAll('"', '&quot;')
            .replaceAll("'", '&#39;');
    }

    formatAssistantMarkdown(text) {
        const source = String(text ?? '').replaceAll('\r\n', '\n');
        const normalized = this.normalizeChemistryText(source);
        const lines = normalized.split('\n');
        const output = [];

        for (const rawLine of lines) {
            const line = rawLine.trimEnd();
            const trimmed = line.trim();

            if (!trimmed) {
                output.push('');
                continue;
            }

            if (this.looksLikeReactionLine(trimmed)) {
                if (output.length && output[output.length - 1] !== '') {
                    output.push('');
                }
                output.push('```reaction');
                output.push(trimmed);
                output.push('```');
                output.push('');
                continue;
            }

            output.push(line);
        }

        let formatted = output.join('\n');
        formatted = formatted.replace(
            /(?<![\w>])\((E\d+(?:\s*,\s*E\d+)*)\)/g,
            '<span class="citation-chip">($1)</span>',
        );
        return formatted.trim();
    }

    normalizeChemistryText(text) {
        let value = String(text ?? '');
        value = value
            .replaceAll('\\[', '')
            .replaceAll('\\]', '')
            .replaceAll('\\(', '')
            .replaceAll('\\)', '')
            .replace(/\\text\{([^}]*)\}/g, '$1')
            .replace(/\\mathrm\{([^}]*)\}/g, '$1')
            .replace(/\\bf\{([^}]*)\}/g, '$1')
            .replace(/\\rightarrow/g, '→')
            .replace(/\\leftarrow/g, '←')
            .replace(/\\leftrightarrow/g, '↔')
            .replace(/\\rightharpoonup/g, '→')
            .replace(/\\cdot/g, '·')
            .replace(/\\,/g, ' ')
            .replace(/\\!/g, '')
            .replace(/\\%/g, '%');
        value = value.replace(/([A-Za-z])_(\d+)/g, '$1$2');
        value = value.replace(/([A-Za-z])\^\{?(\d+)\}?/g, '$1$2');
        value = value.replace(/\\+/g, '');
        return value;
    }

    looksLikeReactionLine(text) {
        if (!text) return false;
        if (!/(?:→|->|⇌|<=>|↔)/.test(text)) return false;
        if (/^[-*]\s+/.test(text)) return false;
        if (/^###?\s+/.test(text)) return false;
        return /[A-Za-z]/.test(text) && /[A-Z][a-z]?\d?/.test(text);
    }

    async handleUpload(files) {
        if (!files.length) return;
        const miniBar = document.querySelector('.mini-fill');
        const miniProgress = document.querySelector('.mini-progress');
        
        for (const file of files) {
            try {
                miniProgress.classList.remove('hidden');
                miniBar.style.width = '20%';
                
                const formData = new FormData();
                formData.append('file', file);
                
                const result = await this.apiFetch('/documents', { method: 'POST', body: formData });
                
                miniBar.style.width = '100%';
                this.showToast(`Uploaded ${file.name}`);
                await this.loadDocuments();
                
                // Switch to it immediately
                await this.selectDocument(result.document_id);
                
            } catch (err) {
                this.showToast(`Upload failed for ${file.name}`, 'error');
            } finally {
                setTimeout(() => miniProgress.classList.add('hidden'), 2000);
            }
        }
    }

    startStatusPoller() {
        setInterval(async () => {
            if (this.documents.size > 0) {
                const needsPolling = Array.from(this.documents.values()).some(d => d.status === 'processing');
                if (needsPolling) {
                    await this.loadDocuments();
                    if (this.currentDocId) {
                        await this.loadDocumentStatus(this.currentDocId);
                    }
                }
            }
        }, 3000);
    }

    // --- Chat & Streaming ---

    async handleSendMessage() {
        const text = this.els.chatInput.value.trim();
        if (!text || this.isStreaming || !this.currentDocId) return;

        const draftText = text;
        this.els.chatInput.value = '';
        this.appendMessage('user', text);
        this.isStreaming = true;
        this.els.sendBtn.disabled = true;
        this.setChatStatus('loading', 'Retrieving grounded evidence');
        this.showTypingIndicator();

        try {
            // 1. Ensure Session
            if (!this.currentSessionId) {
                const sData = await this.apiFetch('/chat/sessions', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ document_id: this.currentDocId })
                });
                this.currentSessionId = sData.session_id;
            }

            // 2. Start Streaming (POST SSE)
            const response = await this.apiStreamFetch(`/chat/sessions/${this.currentSessionId}/stream`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ message: text, max_evidence: 8 })
            });

            let fullText = '';
            let botMsgEl = null;
            let contentEl = null;

            const reader = response.body.getReader();
            const decoder = new TextDecoder();

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;

                const chunk = decoder.decode(value);
                const lines = chunk.split('\n');
                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        const data = line.slice(6);
                        if (data.trim().startsWith('[Error]')) {
                            throw new Error(data.trim().replace(/^\[Error\]\s*/, '') || 'The chat request failed');
                        }
                        if (!botMsgEl) {
                            this.hideTypingIndicator();
                            botMsgEl = this.appendMessage('bot', '');
                            contentEl = botMsgEl.querySelector('.msg-content');
                            contentEl.classList.add('streaming-draft');
                        }
                        console.log('[API] STREAM chunk', data);
                        fullText += data;
                        contentEl.textContent = fullText;
                        this.setChatStatus('drafting', 'Synthesizing answer from the retrieved evidence');
                        this.els.chatMessages.scrollTop = this.els.chatMessages.scrollHeight;
                    }
                }
            }
            
            if (botMsgEl && contentEl) {
                contentEl.classList.remove('streaming-draft');
                contentEl.innerHTML = marked.parse(this.formatAssistantMarkdown(fullText));
                this.decorateRenderedMarkdown(contentEl);
            }

            // After stream, fetch the full response details and show evidence.
            const sessionData = await this.restoreSession(this.currentDocId, { preserveMessages: true });
            if (botMsgEl && sessionData?.latest_response) {
                this.setAssistantMeta(botMsgEl, sessionData.latest_response);
            }
            this.setChatStatus('ready', 'Answer grounded in retrieved patent evidence');
            this.hideTypingIndicator();

        } catch (err) {
            this.hideTypingIndicator();
            this.appendMessage('bot', `**Error**: ${err.message}`);
            this.setChatStatus('error', 'The chat request failed');
            this.els.chatInput.value = draftText;
            this.els.chatInput.dispatchEvent(new Event('input', { bubbles: true }));
            this.els.chatInput.focus();
        } finally {
            this.hideTypingIndicator();
            this.isStreaming = false;
            const chatEnabled = this.currentDocId
                ? (this.documents.get(this.currentDocId)?.readiness === 'ready' || this.documents.get(this.currentDocId)?.readiness === 'needs_review')
                : false;
            this.els.sendBtn.disabled = !chatEnabled || !this.els.chatInput.value.trim();
        }
    }

    async sendDemoQuestion(question) {
        let doc = this.currentDocId ? this.documents.get(this.currentDocId) : null;
        if (!doc) {
            doc = Array.from(this.documents.values()).find((item) =>
                item.readiness === 'ready' || item.readiness === 'needs_review',
            ) || null;
        }
        if (!doc) {
            this.showToast('Select a ready document first', 'error');
            return;
        }
        if (doc.document_id !== this.currentDocId) {
            await this.selectDocument(doc.document_id);
        }
        this.els.chatInput.value = question;
        this.els.chatInput.dispatchEvent(new Event('input', { bubbles: true }));
        await this.handleSendMessage();
    }

    async restoreSession(docId, options = {}) {
        const preserveMessages = Boolean(options.preserveMessages);
        try {
            const data = await this.apiFetch(`/chat/documents/${docId}/session`, {
                method: 'GET',
            }, { allowStatuses: [404] });
            if (!data) {
                if (!preserveMessages) {
                    this.els.evidenceList.innerHTML = '';
                }
                return null;
            }
            this.currentSessionId = data.session_id;
            if (!preserveMessages) {
                this.els.chatMessages.innerHTML = '';
                (data.messages || []).forEach((message) => {
                    this.appendMessage(message.role === 'assistant' ? 'bot' : 'user', message.content || '');
                });
                if (!data.messages || data.messages.length === 0) {
                    this.renderDocumentShell(this.documents.get(docId));
                }
            }
            this.renderLatestEvidence(data.latest_response);
            return data;
        } catch (err) {
            this.showToast('Failed to restore session', 'error');
            return null;
        }
    }

    renderLatestEvidence(latest) {
        const evidence = latest?.evidence || [];
        this.currentResponseId = latest?.response_id || null;
        if (!evidence.length) {
            this.renderEmptyEvidenceState();
            this.setChatStatus('idle', 'Ask a question to retrieve evidence');
            return;
        }
        this.els.evidenceList.innerHTML = '';
        evidence.forEach((item) => {
            const row = document.createElement('div');
            row.className = 'evidence-row';
            const confidence = item.score != null ? this.formatScore(item.score) : '—';
            row.innerHTML = `
                <div class="evidence-row-top">
                    <div class="evidence-title">E${item.evidence_id} · p.${item.page_number}</div>
                    <div class="evidence-badges">
                        <span class="evidence-badge">${item.section || 'Unsectioned'}</span>
                        <span class="evidence-badge">${item.source || 'source'}</span>
                        <span class="evidence-badge">${confidence}</span>
                    </div>
                </div>
                <div class="evidence-text">${marked.parse(this.normalizeChemistryText(item.text || ''))}</div>
            `;
            this.decorateRenderedMarkdown(row.querySelector('.evidence-text'));
            this.els.evidenceList.appendChild(row);
        });
        if (latest?.insufficient_evidence) {
            this.setChatStatus('insufficient', 'Answer flagged as insufficient evidence');
        }
        this.els.closeInspector.textContent = '×';
    }

    showTypingIndicator() {
        if (this.typingIndicatorVisible) return;
        this.typingIndicatorVisible = true;
        this.typingIndicator = document.createElement('div');
        this.typingIndicator.className = 'message-v2 bot typing-indicator';
        this.typingIndicator.innerHTML = `
            <div class="msg-avatar bot">AI</div>
            <div class="typing-bubble" aria-label="AI is typing" role="status" aria-live="polite">
                <span></span>
                <span></span>
                <span></span>
            </div>
        `;
        this.els.chatMessages.appendChild(this.typingIndicator);
        this.els.chatMessages.scrollTop = this.els.chatMessages.scrollHeight;
    }

    hideTypingIndicator() {
        if (this.typingIndicator) {
            this.typingIndicator.remove();
            this.typingIndicator = null;
        }
        this.typingIndicatorVisible = false;
    }

    setChatStatus(kind, text) {
        if (!this.els.chatStatusBanner) return;
        if (!text) {
            this.els.chatStatusBanner.hidden = true;
            this.els.chatStatusBanner.textContent = '';
            this.els.chatStatusBanner.className = 'chat-status-banner';
            return;
        }
        this.els.chatStatusBanner.hidden = false;
        this.els.chatStatusBanner.className = `chat-status-banner ${kind}`;
        this.els.chatStatusBanner.innerHTML = `
            <span class="status-dot"></span>
            <span>${text}</span>
        `;
    }

    formatScore(score) {
        const value = Number(score);
        if (Number.isNaN(value)) return '—';
        return `score ${value.toFixed(2)}`;
    }

    appendMessage(role, text) {
        const msg = document.createElement('div');
        msg.className = 'message-v2';
        if (!text) {
            msg.classList.add('empty');
        }
        const renderedText = role === 'bot' ? this.formatAssistantMarkdown(text) : text;
        msg.innerHTML = `
            <div class="msg-avatar ${role}">${role === 'bot' ? 'AI' : 'U'}</div>
            <div class="message-body">
                <div class="msg-content">${marked.parse(renderedText)}</div>
                ${role === 'bot' ? '<div class="msg-footer" hidden></div>' : ''}
            </div>
        `;
        if (role === 'bot') {
            this.decorateRenderedMarkdown(msg.querySelector('.msg-content'));
        }
        this.els.chatMessages.appendChild(msg);
        this.els.chatMessages.scrollTop = this.els.chatMessages.scrollHeight;
        return msg;
    }

    setAssistantMeta(messageEl, latestResponse) {
        if (!messageEl || !latestResponse) return;
        const footer = messageEl.querySelector('.msg-footer');
        if (!footer) return;
        const parts = [];
        if (latestResponse.model) {
            parts.push(`Model ${latestResponse.model}`);
        }
        if (typeof latestResponse.estimated_cost_usd === 'number') {
            parts.push(`API cost ${this.formatCost(latestResponse.estimated_cost_usd)}`);
        }
        if (latestResponse.confidence) {
            parts.push(`Confidence ${String(latestResponse.confidence).toUpperCase()}`);
        }
        if (!parts.length) return;
        footer.hidden = false;
        footer.textContent = parts.join(' · ');
    }

    formatCost(value) {
        const amount = Number(value);
        if (!Number.isFinite(amount)) return '$0.00';
        if (amount > 0 && amount < 0.01) {
            return `$${amount.toFixed(4)}`;
        }
        return `$${amount.toFixed(2)}`;
    }

    decorateRenderedMarkdown(root) {
        if (!root) return;
        root.classList.add('assistant-markdown');

        const directChildren = Array.from(root.children);
        const firstParagraph = directChildren.find((node) => node.tagName === 'P' && node.textContent.trim().length > 0);
        if (firstParagraph) {
            firstParagraph.classList.add('answer-intro');
        }

        directChildren.forEach((node) => {
            const text = node.textContent?.trim() || '';
            const lower = text.toLowerCase();
            if (node.tagName === 'H1' || node.tagName === 'H2' || node.tagName === 'H3' || node.tagName === 'H4') {
                node.classList.add('answer-section');
                if (/^(summary|main reactions|side reactions|evidence|notes|reaction|conditions)$/i.test(text)) {
                    node.classList.add('answer-section-major');
                }
            }
            if (lower.includes('weak evidence match') || lower.includes('the retrieved chunks only loosely support') || lower.includes('treat it as tentative')) {
                node.classList.add('answer-callout', 'answer-callout-weak');
            }
        });

        const reactionBlocks = root.querySelectorAll('pre > code.language-reaction, code.language-reaction');
        reactionBlocks.forEach((code) => {
            code.closest('pre')?.classList.add('reaction-block');
        });

        const blocks = root.querySelectorAll('p, li, blockquote');
        blocks.forEach((node) => {
            const text = node.textContent?.trim() || '';
            if (this.looksLikeReactionLine(text)) {
                node.classList.add('reaction-inline');
            }
            if (/^\(E\d+(?:\s*,\s*E\d+)*\)$/.test(text)) {
                node.classList.add('citation-line');
            }
        });

        const evidenceLabels = root.querySelectorAll('strong, b');
        evidenceLabels.forEach((node) => {
            const text = node.textContent?.trim() || '';
            if (/^(summary|main reactions|side reactions|evidence|notes|reaction|conditions):?$/i.test(text)) {
                node.classList.add('answer-label');
            }
        });
    }

    showToast(msg, type = 'success') {
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = msg;
        document.getElementById('toast-container').appendChild(toast);
        setTimeout(() => toast.remove(), 3000);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new PatentBot();
});
