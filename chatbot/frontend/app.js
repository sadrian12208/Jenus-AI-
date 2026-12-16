/**
 * JENUS 2.0 — Next-Gen AI Workspace & Antigravity IDE
 * Full Functional Implementation (Banglish Plan Approved)
 */

class JENUS {
    constructor() {
        // Core state
        this.conversations = [];
        this.currentConversation = null;
        this.currentModel = 'jenus';
        this.isTyping = false;
        this.speechRecognition = null;
        this.isRecordingVoice = false;

        // Models specification
        this.models = {
            'jenus': { name: 'JENUS', desc: 'Most intelligent model (balanced & multimodal)' },
            'jenus-ultra': { name: 'JENUS Ultra', desc: 'Deep reasoning, mathematical analysis & logic' },
            'jenus-coder': { name: 'JENUS Coder', desc: 'Antigravity architecture & full-stack programming' },
            'jenus-speed': { name: 'JENUS Speed', desc: 'Ultra-low latency instant replies' }
        };

        // User settings (persisted in localStorage)
        this.settings = {
            theme: 'dark',
            fontSize: 14,
            autoSave: true,
            wordWrap: true,
            zoomLevel: 100,
            aiEndpoint: '',
            aiApiKey: '',
            aiModel: 'jenus-v2-instruct',
            useLiveApi: false,
            customInstructions: 'You are JENUS 2.0, an elite AI assistant and software engineer.'
        };

        // Virtual File System (VFS) for Antigravity IDE — starts EMPTY
        this.ideFiles = {};
        this.currentWorkspaceName = null;
        this.contextMenuTarget = null;

        // Sample project template (loaded only when user clicks "Load Sample Project")
        this.sampleFiles = {};

        // Open tabs & active tab in IDE — start with nothing open
        this.openTabs = [];
        this.activeTab = null;
        this.closedTabsHistory = [];
        this.unsavedFiles = new Set();

        // Projects list
        this.projects = [
            { id: 1, name: 'LLM Training Pipeline', desc: 'PyTorch deep learning model workflows', date: '2026-09-10', chatsCount: 6, pinned: true },
            { id: 2, name: 'Missile Defense Dynamics', desc: 'Aerodynamic trajectory simulations', date: '2026-09-08', chatsCount: 4, pinned: false },
            { id: 3, name: 'Future Quantum OS', desc: 'Next-gen distributed operating kernel', date: '2026-09-05', chatsCount: 2, pinned: false }
        ];

        // Library items
        this.libraryItems = [
            { id: 1, name: 'Project Architecture Plan.docx', type: 'documents', size: '245 KB', date: '2026-09-12' },
            { id: 2, name: 'Neural Network Diagram.png', type: 'images', size: '1.2 MB', date: '2026-09-11' },
            { id: 3, name: 'Antigravity IDE Design Spec.txt', type: 'documents', size: '54 KB', date: '2026-09-09' },
            { id: 4, name: 'Cyberpunk Banner.jpg', type: 'images', size: '3.4 MB', date: '2026-09-07' },
            { id: 5, name: 'Model Weights Config.json', type: 'code', size: '12 KB', date: '2026-09-06' }
        ];

        // Images gallery
        this.imagesGallery = [
            { id: 1, prompt: 'Cyberpunk futuristic neon city with flying cars and holographic ads', gradient: 'gradient-1', date: '2026-09-13' },
            { id: 2, prompt: 'Hyperrealistic portrait of a robotic astronaut on Mars', gradient: 'gradient-3', date: '2026-09-12' },
            { id: 3, prompt: 'Dark glassmorphic code interface glowing red and cyan', gradient: 'gradient-2', date: '2026-09-11' },
            { id: 4, prompt: 'Minimalist landscape of glowing mountains under northern lights', gradient: 'gradient-4', date: '2026-09-10' }
        ];

        // Terminal history
        this.terminalHistory = [];
        this.terminalCommandHistory = [];
        this.terminalHistoryIndex = -1;

        // Boot
        this.init();
    }

    init() {
        this.loadLocalStorage();
        this.loadTheme();
        this.bindEvents();
        this.setupIdeInteractivity();
        this.setupLibrary();
        this.setupImagesView();
        this.setupProjectsView();
        this.setupModals();
        this.setupCommandPalette();
        this.setupTerminal();
        this.renderConversationList();
        this.updateModelDisplay();
        this.renderIdeEditor();
        this.renderFileTree();
        this.setupContextMenuListeners();
    }

    /* ==========================================================
       PHASE 1: LOCAL STORAGE & DATA LAYER
       ========================================================== */
    loadLocalStorage() {
        // Load Settings
        try {
            const savedSettings = localStorage.getItem('jenus-settings');
            if (savedSettings) {
                this.settings = { ...this.settings, ...JSON.parse(savedSettings) };
            }
        } catch (e) { console.error('Error loading settings', e); }

        // Load Conversations
        try {
            const savedConvs = localStorage.getItem('jenus-conversations');
            if (savedConvs) {
                this.conversations = JSON.parse(savedConvs);
            }
        } catch (e) { console.error('Error loading conversations', e); }

        // If no conversations exist, create default
        if (!this.conversations || this.conversations.length === 0) {
            this.conversations = [{
                id: Date.now(),
                title: 'New Conversation',
                messages: [],
                model: this.currentModel,
                pinned: false,
                hidden: false,
                createdAt: new Date().toISOString()
            }];
        }

        // Active conversation
        const activeId = localStorage.getItem('jenus-active-conv-id');
        this.currentConversation = this.conversations.find(c => c.id == activeId) || this.conversations[0];

        // Load IDE Virtual File System (replace, don't merge with defaults)
        try {
            const savedFiles = localStorage.getItem('jenus-ide-files');
            if (savedFiles) {
                const parsed = JSON.parse(savedFiles);
                // Wipe legacy dummy state if present
                if (parsed['app.js'] && parsed['app.js'].content.includes('JENUS IDE Initialized') && Object.keys(parsed).length <= 3) {
                    localStorage.removeItem('jenus-ide-files');
                    localStorage.removeItem('jenus-ide-tabs');
                    localStorage.removeItem('jenus-workspace-name');
                    this.ideFiles = {};
                } else {
                    this.ideFiles = parsed;
                }
            }
            const savedWsName = localStorage.getItem('jenus-workspace-name');
            if (savedWsName) this.currentWorkspaceName = savedWsName;
        } catch (e) { console.error('Error loading VFS', e); }

        // Load IDE Open Tabs
        try {
            const savedTabs = localStorage.getItem('jenus-ide-tabs');
            if (savedTabs) {
                this.openTabs = JSON.parse(savedTabs);
                // Clean out tabs whose files no longer exist
                this.openTabs = this.openTabs.filter(f => this.ideFiles[f]);
            }
            const savedActiveTab = localStorage.getItem('jenus-ide-active-tab');
            if (savedActiveTab && this.ideFiles[savedActiveTab]) {
                this.activeTab = savedActiveTab;
            } else {
                this.activeTab = this.openTabs.length > 0 ? this.openTabs[0] : null;
            }
        } catch (e) { console.error('Error loading IDE tabs', e); }

        // Load Projects
        try {
            const savedProjects = localStorage.getItem('jenus-projects');
            if (savedProjects) {
                this.projects = JSON.parse(savedProjects);
            }
        } catch (e) { console.error('Error loading projects', e); }

        // Load Library
        try {
            const savedLib = localStorage.getItem('jenus-library');
            if (savedLib) {
                this.libraryItems = JSON.parse(savedLib);
            }
        } catch (e) { console.error('Error loading library', e); }

        // Load Images
        try {
            const savedImages = localStorage.getItem('jenus-images');
            if (savedImages) {
                this.imagesGallery = JSON.parse(savedImages);
            }
        } catch (e) { console.error('Error loading images', e); }
    }

    saveConversationsToStorage() {
        try {
            localStorage.setItem('jenus-conversations', JSON.stringify(this.conversations));
            if (this.currentConversation) {
                localStorage.setItem('jenus-active-conv-id', this.currentConversation.id);
            }
        } catch (e) { console.error('Error saving conversations', e); }
    }

    saveIdeFilesToStorage() {
        try {
            localStorage.setItem('jenus-ide-files', JSON.stringify(this.ideFiles));
            localStorage.setItem('jenus-ide-tabs', JSON.stringify(this.openTabs));
            if (this.activeTab) {
                localStorage.setItem('jenus-ide-active-tab', this.activeTab);
            }
        } catch (e) { console.error('Error saving IDE files', e); }
    }

    saveSettingsToStorage() {
        try {
            localStorage.setItem('jenus-settings', JSON.stringify(this.settings));
        } catch (e) { console.error('Error saving settings', e); }
    }

    /* ==========================================================
       VIEW NAVIGATION
       ========================================================== */
    showChatView() {
        ['ideView', 'imagesView', 'projectsView', 'libraryView'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.classList.remove('active');
        });
        document.querySelectorAll('.sidebar-nav .nav-item').forEach(item => item.classList.remove('active'));
    }

    showIdeView() {
        ['imagesView', 'projectsView', 'libraryView'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.classList.remove('active');
        });
        const ideView = document.getElementById('ideView');
        if (ideView) ideView.classList.add('active');
        this.renderIdeEditor();
    }

    showImagesView() {
        ['ideView', 'projectsView', 'libraryView'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.classList.remove('active');
        });
        const el = document.getElementById('imagesView');
        if (el) el.classList.add('active');
        this.renderImagesGallery();
    }

    showProjectsView() {
        ['ideView', 'imagesView', 'libraryView'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.classList.remove('active');
        });
        const el = document.getElementById('projectsView');
        if (el) el.classList.add('active');
        this.renderProjectsList();
    }

    showLibraryView() {
        ['ideView', 'imagesView', 'projectsView'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.classList.remove('active');
        });
        const el = document.getElementById('libraryView');
        if (el) el.classList.add('active');
        this.renderLibrary();
    }

    /* ==========================================================
       PHASE 2: MAIN CHAT & CONVERSATION FUNCTIONALITY
       ========================================================== */
    bindEvents() {
        const messageInput = document.getElementById('messageInput');
        const sendBtn = document.getElementById('sendBtn');
        const newChatBtn = document.getElementById('newChatBtn');
        const sidebarLogo = document.getElementById('sidebarLogo');
        const voiceBtn = document.getElementById('voiceBtn');
        const mobileMenuBtn = document.getElementById('mobileMenuBtn');
        const sidebar = document.getElementById('sidebar');
        const sidebarToggle = document.getElementById('sidebarToggle');
        const searchInput = document.getElementById('searchInput');

        // Logo click -> Main chat
        if (sidebarLogo) {
            sidebarLogo.addEventListener('click', () => {
                this.showChatView();
                this.renderMessages();
            });
        }

        // New Chat button
        if (newChatBtn) {
            newChatBtn.addEventListener('click', (e) => {
                e.preventDefault();
                this.showChatView();
                this.createNewConversation();
                if (messageInput) messageInput.focus();
                this.showToast('Started new conversation', 'info');
            });
        }

        // Send button
        if (sendBtn) {
            sendBtn.addEventListener('click', () => this.sendMessage());
        }

        // Keyboard enter to send
        if (messageInput) {
            messageInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    this.sendMessage();
                }
            });

            messageInput.addEventListener('input', () => {
                messageInput.style.height = 'auto';
                messageInput.style.height = Math.min(messageInput.scrollHeight, 200) + 'px';
            });
        }

        // Voice input button
        if (voiceBtn) {
            voiceBtn.addEventListener('click', () => this.toggleVoiceInput());
        }

        // Mobile menu toggle
        if (mobileMenuBtn) {
            mobileMenuBtn.addEventListener('click', () => this.toggleMobileMenu());
        }

        // Sidebar collapse / expand
        if (sidebarToggle && sidebar) {
            sidebarToggle.addEventListener('click', () => {
                sidebar.classList.toggle('collapsed');
            });
        }

        // Sidebar resize handle
        const resizeHandle = document.getElementById('sidebarResizeHandle');
        if (resizeHandle && sidebar) {
            let isResizing = false;
            let startX = 0;
            let startWidth = 0;

            resizeHandle.addEventListener('mousedown', (e) => {
                isResizing = true;
                startX = e.clientX;
                startWidth = sidebar.offsetWidth;
                resizeHandle.classList.add('active');
                document.body.style.cursor = 'col-resize';
                document.body.style.userSelect = 'none';
            });

            document.addEventListener('mousemove', (e) => {
                if (!isResizing) return;
                const diff = e.clientX - startX;
                const newWidth = Math.min(Math.max(startWidth + diff, 200), 520);
                sidebar.style.width = newWidth + 'px';
            });

            document.addEventListener('mouseup', () => {
                if (isResizing) {
                    isResizing = false;
                    resizeHandle.classList.remove('active');
                    document.body.style.cursor = '';
                    document.body.style.userSelect = '';
                }
            });
        }

        // Search chats input
        if (searchInput) {
            searchInput.addEventListener('input', (e) => {
                const query = e.target.value.toLowerCase().trim();
                this.renderConversationList(query);
            });
        }

        // Main Navigation view toggles
        const jenusIdeNav = document.getElementById('jenusIdeNav');
        if (jenusIdeNav) jenusIdeNav.addEventListener('click', (e) => { e.preventDefault(); this.showIdeView(); });

        const imagesNav = document.getElementById('imagesNav');
        if (imagesNav) imagesNav.addEventListener('click', (e) => { e.preventDefault(); this.showImagesView(); });

        const projectsNav = document.getElementById('projectsNav');
        if (projectsNav) projectsNav.addEventListener('click', (e) => { e.preventDefault(); this.showProjectsView(); });

        const libraryNav = document.getElementById('libraryNav');
        if (libraryNav) libraryNav.addEventListener('click', (e) => { e.preventDefault(); this.showLibraryView(); });

        // Attach Button & Dropdown
        const attachBtn = document.getElementById('attachBtn');
        const attachDropdown = document.getElementById('attachDropdown');
        if (attachBtn && attachDropdown) {
            attachBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                attachDropdown.classList.toggle('active');
            });

            attachDropdown.addEventListener('click', (e) => {
                const item = e.target.closest('.attach-dropdown-item');
                if (!item) return;
                const action = item.dataset.action;
                attachDropdown.classList.remove('active');

                if (action === 'create-image') {
                    this.showImagesView();
                } else if (action === 'upload-file') {
                    const input = document.createElement('input');
                    input.type = 'file';
                    input.multiple = true;
                    input.onchange = () => {
                        if (input.files.length > 0) {
                            const names = Array.from(input.files).map(f => f.name).join(', ');
                            if (messageInput) {
                                messageInput.value = `[Attached: ${names}] ` + messageInput.value;
                                messageInput.focus();
                                this.showToast(`Attached ${input.files.length} file(s)`, 'success');
                            }
                        }
                    };
                    input.click();
                } else if (action === 'web-search') {
                    if (messageInput) {
                        messageInput.value = 'Web Search: ' + messageInput.value.replace(/^Web Search:\s*/, '');
                        messageInput.focus();
                    }
                } else if (action === 'open-ide') {
                    this.showIdeView();
                } else if (action === 'media') {
                    const input = document.createElement('input');
                    input.type = 'file';
                    input.accept = 'image/*,video/*';
                    input.onchange = () => {
                        if (input.files.length > 0) {
                            messageInput.value = `[Media: ${input.files[0].name}] ` + messageInput.value;
                            messageInput.focus();
                            this.showToast('Media attached', 'success');
                        }
                    };
                    input.click();
                } else if (action === 'mention') {
                    if (messageInput) {
                        messageInput.value += '@';
                        messageInput.focus();
                    }
                }
            });
        }

        // Model selector dropdown
        const modelSelector = document.querySelector('.model-selector-small');
        const modelDropdown = document.getElementById('modelDropdown');
        if (modelSelector && modelDropdown) {
            modelSelector.addEventListener('click', (e) => {
                e.stopPropagation();
                modelDropdown.classList.toggle('active');
            });

            modelDropdown.querySelectorAll('.model-option').forEach(option => {
                option.addEventListener('click', () => {
                    const modelKey = option.dataset.model;
                    if (this.models[modelKey]) {
                        this.currentModel = modelKey;
                        if (this.currentConversation) {
                            this.currentConversation.model = modelKey;
                            this.saveConversationsToStorage();
                        }
                        this.updateModelDisplay();
                        modelDropdown.querySelectorAll('.model-option').forEach(o => o.classList.remove('active'));
                        option.classList.add('active');
                        modelDropdown.classList.remove('active');
                        this.showToast(`Switched model to ${this.models[modelKey].name}`, 'info');
                    }
                });
            });
        }

        // Suggestion cards on welcome screen
        document.querySelectorAll('.suggestion-card').forEach(card => {
            card.addEventListener('click', () => {
                const prompt = card.dataset.prompt;
                if (prompt === 'Create an image') {
                    this.showImagesView();
                } else if (prompt === 'Open JENUS IDE') {
                    this.showIdeView();
                } else if (prompt === 'Search the web') {
                    if (messageInput) {
                        messageInput.value = 'Web Search: ';
                        messageInput.focus();
                    }
                } else if (prompt === 'Write or edit') {
                    if (messageInput) {
                        messageInput.value = 'Write a comprehensive full-stack architecture design for: ';
                        messageInput.focus();
                    }
                } else {
                    if (messageInput) {
                        messageInput.value = prompt;
                        this.sendMessage();
                    }
                }
            });
        });

        // Global click to close popups
        document.addEventListener('click', (e) => {
            if (attachDropdown && !attachDropdown.contains(e.target) && e.target !== attachBtn) {
                attachDropdown.classList.remove('active');
            }
            if (modelDropdown && !modelDropdown.contains(e.target) && !e.target.closest('.model-selector-small')) {
                modelDropdown.classList.remove('active');
            }
            if (!e.target.closest('.conversation-actions')) {
                document.querySelectorAll('.conversation-actions.active').forEach(el => el.classList.remove('active'));
            }
            if (!e.target.closest('.project-dropdown-container')) {
                document.querySelectorAll('.project-dropdown-container.active').forEach(el => el.classList.remove('active'));
            }
        });

        // Upgrade button in chat header
        const upgradeBtn = document.querySelector('.chat-header .upgrade-btn');
        if (upgradeBtn) {
            upgradeBtn.addEventListener('click', () => this.openModal('premium'));
        }

        const planBadge = document.querySelector('.chat-header .plan-badge');
        if (planBadge) {
            planBadge.addEventListener('click', () => this.openModal('premium'));
            planBadge.style.cursor = 'pointer';
        }
    }

    createNewConversation() {
        const newConv = {
            id: Date.now(),
            title: 'New Conversation',
            messages: [],
            model: this.currentModel,
            pinned: false,
            hidden: false,
            createdAt: new Date().toISOString()
        };

        this.conversations.unshift(newConv);
        this.currentConversation = newConv;
        this.saveConversationsToStorage();
        this.renderConversationList();
        this.renderMessages();
    }

    renderConversationList(filter = '') {
        const list = document.getElementById('conversationList');
        if (!list) return;

        // Filter and sort: pinned first
        let filtered = this.conversations.filter(c => !c.hidden);
        if (filter) {
            filtered = filtered.filter(c => 
                c.title.toLowerCase().includes(filter) ||
                (c.messages && c.messages.some(m => m.content.toLowerCase().includes(filter)))
            );
        }

        filtered.sort((a, b) => {
            if (a.pinned === b.pinned) return b.id - a.id;
            return a.pinned ? -1 : 1;
        });

        if (filtered.length === 0) {
            list.innerHTML = '<div style="padding:12px; font-size:12px; color:#71717a; text-align:center;">No conversations found</div>';
            return;
        }

        list.innerHTML = filtered.map(conv => {
            const isActive = this.currentConversation && this.currentConversation.id === conv.id;
            return `
                <div class="conversation-item ${isActive ? 'active' : ''}" data-id="${conv.id}">
                    <span style="display:flex; align-items:center; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1;">
                        ${conv.pinned ? '<span class="pinned-badge" title="Pinned">📌</span>' : ''}
                        ${this.escapeHtml(conv.title)}
                    </span>
                    <div class="conversation-actions">
                        <button class="conversation-action-btn" title="Options">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <circle cx="5" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/>
                            </svg>
                        </button>
                        <div class="conversation-dropdown-menu">
                            <div class="dropdown-item" data-action="share">
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8M16 6l-4-4-4 4M12 2v13"/></svg>
                                <span>Share</span>
                            </div>
                            <div class="dropdown-item" data-action="rename">
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>
                                <span>Rename</span>
                            </div>
                            <div class="dropdown-item" data-action="pin">
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
                                <span>${conv.pinned ? 'Unpin chat' : 'Pin chat'}</span>
                            </div>
                            <div class="dropdown-item" data-action="hide">
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 8v13H3V8M1 3h22v5H1zM10 12h4"/></svg>
                                <span>Hide chat</span>
                            </div>
                            <div class="dropdown-divider"></div>
                            <div class="dropdown-item danger" data-action="delete">
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/></svg>
                                <span>Delete</span>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        }).join('');

        // Attach event listeners
        list.querySelectorAll('.conversation-item').forEach(item => {
            item.addEventListener('click', (e) => {
                if (e.target.closest('.conversation-actions')) return;
                const id = parseInt(item.dataset.id);
                this.showChatView();
                this.loadConversation(id);
            });
        });

        // Dropdown toggle
        list.querySelectorAll('.conversation-action-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const container = btn.closest('.conversation-actions');
                const wasActive = container.classList.contains('active');
                document.querySelectorAll('.conversation-actions.active').forEach(c => c.classList.remove('active'));
                if (!wasActive) {
                    container.classList.add('active');
                    const menu = container.querySelector('.conversation-dropdown-menu');
                    const rect = btn.getBoundingClientRect();
                    menu.style.top = Math.min(rect.top, window.innerHeight - 250) + 'px';
                    menu.style.left = (rect.right + 6) + 'px';
                }
            });
        });

        // Dropdown actions
        list.querySelectorAll('.dropdown-item').forEach(actionBtn => {
            actionBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const action = actionBtn.dataset.action;
                const convItem = actionBtn.closest('.conversation-item');
                const convId = parseInt(convItem.dataset.id);
                actionBtn.closest('.conversation-actions').classList.remove('active');
                this.handleConversationAction(action, convId);
            });
        });
    }

    loadConversation(id) {
        const conv = this.conversations.find(c => c.id === id);
        if (conv) {
            this.currentConversation = conv;
            this.currentModel = conv.model || 'jenus';
            this.updateModelDisplay();
            this.renderConversationList();
            this.renderMessages();
            this.saveConversationsToStorage();
        }
    }

    handleConversationAction(action, convId) {
        const conv = this.conversations.find(c => c.id === convId);
        if (!conv) return;

        if (action === 'share') {
            const shareUrl = `${window.location.origin}/share/${convId}`;
            navigator.clipboard.writeText(shareUrl).then(() => {
                this.showToast('Share link copied to clipboard!', 'success');
            }).catch(() => {
                this.showToast(`Share link: ${shareUrl}`, 'info');
            });
        } else if (action === 'rename') {
            const newTitle = prompt('Rename conversation:', conv.title);
            if (newTitle && newTitle.trim()) {
                conv.title = newTitle.trim();
                this.saveConversationsToStorage();
                this.renderConversationList();
                this.showToast('Conversation renamed', 'success');
            }
        } else if (action === 'pin') {
            conv.pinned = !conv.pinned;
            this.saveConversationsToStorage();
            this.renderConversationList();
            this.showToast(conv.pinned ? 'Chat pinned to top' : 'Chat unpinned', 'info');
        } else if (action === 'hide') {
            conv.hidden = true;
            this.saveConversationsToStorage();
            this.renderConversationList();
            this.showToast('Chat hidden', 'info');
        } else if (action === 'delete') {
            this.conversations = this.conversations.filter(c => c.id !== convId);
            if (this.currentConversation && this.currentConversation.id === convId) {
                this.currentConversation = this.conversations[0] || null;
                if (!this.currentConversation) {
                    this.createNewConversation();
                } else {
                    this.renderMessages();
                }
            }
            this.saveConversationsToStorage();
            this.renderConversationList();
            this.showToast('Conversation deleted', 'info');
        }
    }

    async sendMessage() {
        const input = document.getElementById('messageInput');
        if (!input) return;
        const text = input.value.trim();
        if (!text || this.isTyping) return;

        input.value = '';
        input.style.height = 'auto';

        if (!this.currentConversation) {
            this.createNewConversation();
        }

        // Add user message
        this.addMessage('user', text);

        // Auto-title on first message
        if (this.currentConversation.messages.length === 1) {
            this.currentConversation.title = text.slice(0, 36) + (text.length > 36 ? '...' : '');
            this.renderConversationList();
            this.saveConversationsToStorage();
        }

        this.showTypingIndicator();

        // Check if custom live API endpoint is configured
        if (this.settings.useLiveApi && this.settings.aiEndpoint) {
            try {
                const response = await this.callLiveModelApi(text);
                this.hideTypingIndicator();
                this.addMessage('assistant', response);
                return;
            } catch (err) {
                console.warn('Live API call failed, falling back to simulated engine:', err);
                this.showToast('Live API unavailable — using local engine', 'error');
            }
        }

        // Default intelligent response simulation
        await this.simulateAiResponse(text);
    }

    async callLiveModelApi(userText) {
        const payload = {
            model: this.settings.aiModel || 'jenus-v2-instruct',
            messages: [
                { role: 'system', content: this.settings.customInstructions },
                ...this.currentConversation.messages.map(m => ({ role: m.role, content: m.content }))
            ]
        };

        const res = await fetch(this.settings.aiEndpoint, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                ...(this.settings.aiApiKey ? { 'Authorization': `Bearer ${this.settings.aiApiKey}` } : {})
            },
            body: JSON.stringify(payload)
        });

        if (!res.ok) throw new Error(`HTTP error ${res.status}`);
        const data = await res.json();
        return data.choices?.[0]?.message?.content || data.response || JSON.stringify(data);
    }

    async simulateAiResponse(userText) {
        await new Promise(r => setTimeout(r, 600 + Math.random() * 800));

        const lower = userText.toLowerCase();
        let reply = '';

        if (lower.includes('hello') || lower.includes('hi') || lower.includes('hey')) {
            reply = `Hello! I'm **JENUS 2.0**, your AI copilot and system architect. How can I assist you with code, systems, or analysis today?`;
        } else if (lower.includes('ide') || lower.includes('code') || lower.includes('build')) {
            reply = `You can switch directly to **JENUS IDE** by clicking the IDE item on the left sidebar.
It comes equipped with:
- Multi-file tab management & VFS
- Live syntax highlighting & line numbers
- Integrated terminal with shell command execution
- **JENUS AI Copilot** for real-time coding assistance.`;
        } else if (lower.includes('image') || lower.includes('draw')) {
            reply = `I can synthesize high-definition visuals for your projects. Click on **Images** in the navigation bar to open the creative generation studio.`;
        } else if (lower.includes('terminal') || lower.includes('bash') || lower.includes('cmd')) {
            reply = `In the **JENUS IDE**, press \`Ctrl+\` \` or toggle the bottom panel to launch the interactive terminal. You can run \`help\`, \`ls\`, \`node <file>\`, and inspect git states.`;
        } else if (lower.includes('model') || lower.includes('api') || lower.includes('train')) {
            reply = `### Connecting Your Custom Model / Training Server:
1. Open **Profile > Settings > AI Backend & API**.
2. Enter your custom model endpoint (e.g. \`http://localhost:8000/v1/chat/completions\`).
3. Toggle **Enable Live API Endpoint**.
All queries will immediately route straight to your trained model backend!`;
        } else {
            const replies = [
                `I've analyzed your prompt: "${userText}".\n\nHere is the recommended architectural breakdown:\n\n\`\`\`javascript\n// Solution implementation\nexport async function handleTask() {\n    const response = await fetch('/api/v2/compute');\n    return await response.json();\n}\n\`\`\`\n\n1. Modular design ensures high cohesion and low coupling.\n2. Virtual filesystem synchronizes state smoothly across tabs.`,
                `Understood! Here is the optimal solution for your request:\n\n- **Efficiency**: Near-zero latency with reactive state updates.\n- **Storage**: Data is securely cached and persisted locally.\n- **Extensibility**: Ready to hook up to your custom backend model whenever training finishes.`,
                `Great inquiry! Here are the core specifications and recommended next steps to achieve this in your workspace.`
            ];
            reply = replies[Math.floor(Math.random() * replies.length)];
        }

        this.hideTypingIndicator();
        this.addMessage('assistant', reply);
    }

    addMessage(role, content) {
        const message = {
            role,
            content,
            timestamp: new Date().toISOString()
        };

        this.currentConversation.messages.push(message);
        this.saveConversationsToStorage();
        this.showWelcome(false);
        this.renderMessage(message);
        this.scrollToBottom();
    }

    renderMessage(msg) {
        const container = document.getElementById('messagesContainer');
        if (!container) return;

        const div = document.createElement('div');
        div.className = `message ${msg.role}`;
        const avatar = msg.role === 'user' ? 'M' : 'J';

        div.innerHTML = `
            <div class="message-avatar">${avatar}</div>
            <div class="message-content">${this.formatMarkdown(msg.content)}</div>
        `;

        // Add copy event to all code buttons in this message
        div.querySelectorAll('.copy-code-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const codeBlock = btn.closest('.code-block-wrapper')?.querySelector('code');
                if (codeBlock) {
                    navigator.clipboard.writeText(codeBlock.innerText).then(() => {
                        btn.textContent = 'Copied!';
                        setTimeout(() => btn.textContent = 'Copy', 2000);
                        this.showToast('Code copied to clipboard', 'success');
                    });
                }
            });
        });

        container.appendChild(div);
    }

    renderMessages() {
        const container = document.getElementById('messagesContainer');
        if (!container) return;
        container.innerHTML = '';

        if (!this.currentConversation || this.currentConversation.messages.length === 0) {
            this.showWelcome(true);
        } else {
            this.showWelcome(false);
            this.currentConversation.messages.forEach(msg => this.renderMessage(msg));
            this.scrollToBottom();
        }
    }

    showWelcome(show) {
        const welcome = document.getElementById('welcomeScreen');
        if (welcome) {
            welcome.style.display = show ? 'flex' : 'none';
        }
    }

    showTypingIndicator() {
        this.isTyping = true;
        const container = document.getElementById('messagesContainer');
        if (!container) return;

        const indicator = document.createElement('div');
        indicator.className = 'message assistant';
        indicator.id = 'typingIndicator';
        indicator.innerHTML = `
            <div class="message-avatar">J</div>
            <div class="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
            </div>
        `;
        container.appendChild(indicator);
        this.scrollToBottom();
    }

    hideTypingIndicator() {
        const el = document.getElementById('typingIndicator');
        if (el) el.remove();
        this.isTyping = false;
    }

    scrollToBottom() {
        const container = document.getElementById('messagesContainer');
        if (container) {
            container.scrollTop = container.scrollHeight;
        }
    }

    formatMarkdown(text) {
        let html = this.escapeHtml(text);

        // Fenced code blocks with copy header
        html = html.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
            const langLabel = lang || 'code';
            return `
                <div class="code-block-wrapper" style="margin: 12px 0; border-radius: 6px; overflow: hidden; background: #0c0c0e; border: 1px solid rgba(255,255,255,0.08);">
                    <div class="code-block-header">
                        <span>${langLabel}</span>
                        <button class="copy-code-btn">Copy</button>
                    </div>
                    <pre style="margin:0; padding:12px; overflow-x:auto; font-family:'Consolas',monospace; font-size:12.5px; line-height:1.5; color:#e2e8f0;"><code>${code}</code></pre>
                </div>
            `;
        });

        // Inline code
        html = html.replace(/`([^`]+)`/g, '<code style="background:rgba(255,255,255,0.08); padding:2px 6px; border-radius:4px; font-size:12px; color:#f43f5e;">$1</code>');

        // Headers
        html = html.replace(/^### (.*$)/gim, '<h3 style="font-size:16px; margin:12px 0 6px 0; color:#f4f4f5;">$1</h3>');
        html = html.replace(/^## (.*$)/gim, '<h2 style="font-size:18px; margin:16px 0 8px 0; color:#f4f4f5;">$1</h2>');

        // Bold & Italic
        html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
        html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

        // Bullet lists
        html = html.replace(/^\- (.*$)/gim, '<li style="margin-left:16px;">$1</li>');

        // Newlines
        html = html.replace(/\n/g, '<br>');

        return html;
    }

    escapeHtml(text) {
        if (!text) return '';
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    toggleVoiceInput(customInput = null, customBtn = null) {
        const btn = customBtn || document.getElementById('voiceBtn');
        const input = customInput || document.getElementById('messageInput');

        const simulateVoice = (promptText = 'Build a responsive web dashboard with modern components') => {
            if (btn) btn.classList.add('recording');
            this.showToast('Listening... (Voice input active)', 'info');
            setTimeout(() => {
                if (input) {
                    input.value += (input.value ? ' ' : '') + promptText;
                    input.focus();
                }
                if (btn) btn.classList.remove('recording');
                this.isRecordingVoice = false;
                this.showToast('Voice transcribed', 'success');
            }, 1400);
        };

        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRec) {
            simulateVoice();
            return;
        }

        if (this.isRecordingVoice) {
            if (this.speechRecognition) {
                try { this.speechRecognition.stop(); } catch (e) {}
            }
            this.isRecordingVoice = false;
            if (this.currentVoiceBtn) this.currentVoiceBtn.classList.remove('recording');
            if (btn) btn.classList.remove('recording');
            return;
        }

        try {
            this.speechRecognition = new SpeechRec();
            this.speechRecognition.continuous = false;
            this.speechRecognition.interimResults = false;
            this.speechRecognition.lang = 'en-US';
            this.currentVoiceBtn = btn;
            this.currentVoiceInput = input;

            this.speechRecognition.onstart = () => {
                this.isRecordingVoice = true;
                if (btn) btn.classList.add('recording');
                this.showToast('Listening... Speak now', 'info');
            };

            this.speechRecognition.onresult = (event) => {
                const transcript = event.results[0][0].transcript;
                if (this.currentVoiceInput) {
                    this.currentVoiceInput.value += (this.currentVoiceInput.value ? ' ' : '') + transcript;
                    this.currentVoiceInput.focus();
                }
                this.showToast('Voice transcribed', 'success');
            };

            this.speechRecognition.onerror = (e) => {
                console.warn('Speech error/blocked:', e);
                simulateVoice('Build a reactive web application with ANTIGRAVITY IDE');
            };

            this.speechRecognition.onend = () => {
                this.isRecordingVoice = false;
                if (btn) btn.classList.remove('recording');
            };

            this.speechRecognition.start();
        } catch (e) {
            console.error('Speech recognition exception', e);
            simulateVoice();
        }
    }

    updateModelDisplay() {
        const model = this.models[this.currentModel] || this.models['jenus'];
        const display = document.getElementById('currentModelDisplay');
        if (display && model) {
            display.textContent = model.name;
        }
    }

    toggleMobileMenu() {
        const sidebar = document.getElementById('sidebar');
        if (!sidebar) return;
        sidebar.classList.toggle('open');
    }

    loadTheme() {
        document.body.setAttribute('data-theme', this.settings.theme || 'dark');
    }

    /* ==========================================================
       PHASE 3: PROFILE DROPDOWN & UNIVERSAL MODALS
       ========================================================== */
    setupModals() {
        const userProfile = document.getElementById('userProfile');
        const profileDropdown = document.getElementById('profileDropdown');
        const modalBackdrop = document.getElementById('appModalBackdrop');
        const modalCloseBtn = document.getElementById('appModalCloseBtn');

        if (userProfile && profileDropdown) {
            userProfile.addEventListener('click', (e) => {
                e.stopPropagation();
                const isCollapsed = document.getElementById('sidebar')?.classList.contains('collapsed');
                if (isCollapsed) {
                    const rect = userProfile.getBoundingClientRect();
                    profileDropdown.style.position = 'fixed';
                    profileDropdown.style.left = (rect.right + 10) + 'px';
                    profileDropdown.style.bottom = (window.innerHeight - rect.bottom) + 'px';
                    profileDropdown.style.top = 'auto';
                } else {
                    profileDropdown.style.position = '';
                    profileDropdown.style.left = '';
                    profileDropdown.style.top = '';
                    profileDropdown.style.bottom = '';
                }
                profileDropdown.classList.toggle('active');
            });

            profileDropdown.addEventListener('click', (e) => {
                const item = e.target.closest('.profile-dropdown-item');
                if (!item) return;
                const action = item.dataset.action;

                if (action === 'help-toggle') {
                    e.stopPropagation();
                    const container = document.getElementById('helpSubmenuContainer');
                    const submenu = document.getElementById('helpSubmenu');
                    if (container && submenu) {
                        container.classList.toggle('active');
                        submenu.classList.toggle('active');
                    }
                    return;
                }

                profileDropdown.classList.remove('active');

                if (action === 'logout') {
                    if (confirm('Log out from JENUS?')) {
                        this.showToast('Logged out successfully', 'info');
                    }
                } else {
                    this.openModal(action);
                }
            });
        }

        if (modalCloseBtn) {
            modalCloseBtn.addEventListener('click', () => this.closeModal());
        }

        if (modalBackdrop) {
            modalBackdrop.addEventListener('click', (e) => {
                if (e.target === modalBackdrop) this.closeModal();
            });
        }

        // Close on Escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                this.closeModal();
                this.closeCommandPalette();
            }
        });
    }

    openModal(type) {
        const backdrop = document.getElementById('appModalBackdrop');
        const title = document.getElementById('appModalTitle');
        const body = document.getElementById('appModalBody');
        if (!backdrop || !title || !body) return;

        let titleText = 'Settings';
        let contentHtml = '';

        switch (type) {
            case 'settings':
                titleText = '⚙️ Settings & Configuration';
                contentHtml = `
                    <div class="modal-tabs" id="settingsTabs">
                        <button class="modal-tab-btn active" data-tab="ai">AI Model & API</button>
                        <button class="modal-tab-btn" data-tab="general">General</button>
                        <button class="modal-tab-btn" data-tab="editor">IDE Editor</button>
                    </div>

                    <!-- Tab: AI Model API -->
                    <div class="modal-tab-content" id="tabContent_ai">
                        <div class="modal-form-group">
                            <label class="modal-label">Live API Endpoint URL</label>
                            <div class="modal-desc">Point this to your model training server or local inference port (e.g. vLLM, Ollama, FastAPI).</div>
                            <input type="text" class="modal-input" id="setting_aiEndpoint" placeholder="http://localhost:8000/v1/chat/completions" value="${this.escapeHtml(this.settings.aiEndpoint || '')}">
                        </div>
                        <div class="modal-form-group">
                            <label class="modal-label">API Key / Token (Optional)</label>
                            <input type="password" class="modal-input" id="setting_aiApiKey" placeholder="Bearer token..." value="${this.escapeHtml(this.settings.aiApiKey || '')}">
                        </div>
                        <div class="modal-form-group">
                            <label class="modal-label">Model Identifier</label>
                            <input type="text" class="modal-input" id="setting_aiModel" placeholder="jenus-v2-instruct" value="${this.escapeHtml(this.settings.aiModel || 'jenus-v2-instruct')}">
                        </div>
                        <div class="modal-form-group" style="display:flex; align-items:center; gap:10px;">
                            <input type="checkbox" id="setting_useLiveApi" ${this.settings.useLiveApi ? 'checked' : ''} style="width:16px; height:16px; accent-color:#ef4444;">
                            <label for="setting_useLiveApi" style="font-size:13px; color:#f4f4f5; cursor:pointer;">Enable Live API Endpoint (Overrides offline simulation)</label>
                        </div>
                    </div>

                    <!-- Tab: General -->
                    <div class="modal-tab-content" id="tabContent_general" style="display:none;">
                        <div class="modal-form-group">
                            <label class="modal-label">Visual Theme</label>
                            <select class="modal-select" id="setting_theme">
                                <option value="dark" ${this.settings.theme === 'dark' ? 'selected' : ''}>Antigravity Dark (Default)</option>
                                <option value="light" ${this.settings.theme === 'light' ? 'selected' : ''}>Solar Light</option>
                            </select>
                        </div>
                        <div class="modal-form-group">
                            <label class="modal-label">Custom AI Persona Instructions</label>
                            <textarea class="modal-textarea" id="setting_customInstructions">${this.escapeHtml(this.settings.customInstructions || '')}</textarea>
                        </div>
                    </div>

                    <!-- Tab: Editor -->
                    <div class="modal-tab-content" id="tabContent_editor" style="display:none;">
                        <div class="modal-form-group">
                            <label class="modal-label">Editor Font Size (px)</label>
                            <input type="number" class="modal-input" id="setting_fontSize" value="${this.settings.fontSize || 14}" min="10" max="28">
                        </div>
                        <div class="modal-form-group" style="display:flex; align-items:center; gap:10px;">
                            <input type="checkbox" id="setting_autoSave" ${this.settings.autoSave ? 'checked' : ''} style="width:16px; height:16px; accent-color:#ef4444;">
                            <label for="setting_autoSave" style="font-size:13px; color:#f4f4f5; cursor:pointer;">Auto Save changes to local storage</label>
                        </div>
                        <div class="modal-form-group" style="display:flex; align-items:center; gap:10px;">
                            <input type="checkbox" id="setting_wordWrap" ${this.settings.wordWrap ? 'checked' : ''} style="width:16px; height:16px; accent-color:#ef4444;">
                            <label for="setting_wordWrap" style="font-size:13px; color:#f4f4f5; cursor:pointer;">Word Wrap long code lines</label>
                        </div>
                    </div>

                    <div class="modal-actions">
                        <button class="modal-btn modal-btn-secondary" id="modalCancelBtn">Cancel</button>
                        <button class="modal-btn" id="saveSettingsBtn">Save Changes</button>
                    </div>
                `;
                break;

            case 'profile':
                titleText = '👤 User Profile';
                contentHtml = `
                    <div style="display:flex; align-items:center; gap:16px; margin-bottom:20px;">
                        <div style="width:60px; height:60px; border-radius:50%; background:#ef4444; color:#fff; display:flex; align-items:center; justify-content:center; font-size:24px; font-weight:700;">J</div>
                        <div>
                            <div style="font-size:16px; font-weight:600; color:#f4f4f5;">JENUS Admin</div>
                            <div style="font-size:12px; color:#ef4444; font-weight:500;">Free Plan (Tier 1)</div>
                        </div>
                    </div>
                    <div class="modal-form-group">
                        <label class="modal-label">Display Name</label>
                        <input type="text" class="modal-input" id="profileName" value="JENUS Admin">
                    </div>
                    <div class="modal-form-group">
                        <label class="modal-label">Email Address</label>
                        <input type="email" class="modal-input" id="profileEmail" value="admin@jenus.ai">
                    </div>
                    <div class="modal-actions">
                        <button class="modal-btn" onclick="window.jenusApp.closeModal(); window.jenusApp.showToast('Profile updated', 'success');">Update Profile</button>
                    </div>
                `;
                break;

            case 'customize':
                titleText = '🎨 Customize JENUS';
                contentHtml = `
                    <div class="modal-form-group">
                        <label class="modal-label">System Behavior & Tone</label>
                        <div class="modal-desc">Define instructions for how the AI responds across both Main Chat and IDE Copilot.</div>
                        <textarea class="modal-textarea" id="customizeInstructions" style="min-height:120px;">${this.escapeHtml(this.settings.customInstructions || '')}</textarea>
                    </div>
                    <div class="modal-actions">
                        <button class="modal-btn" id="saveCustomizeBtn">Save Customization</button>
                    </div>
                `;
                break;

            case 'premium':
                titleText = '✨ Upgrade to JENUS Pro';
                contentHtml = `
                    <div style="text-align:center; padding:10px 0 20px 0;">
                        <div style="font-size:22px; font-weight:700; color:#fff; margin-bottom:8px;">Unlock Next-Gen Antigravity AI</div>
                        <div style="font-size:13px; color:#a1a1aa;">Unlimited high-speed reasoning, deep code architecture, and GPU cluster access.</div>
                    </div>
                    <div style="background:#141416; border:1px solid #ef4444; border-radius:8px; padding:16px; margin-bottom:16px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                            <div style="font-weight:600; color:#f4f4f5; font-size:15px;">PRO TIER</div>
                            <div style="font-size:18px; font-weight:700; color:#ef4444;">$20 <span style="font-size:12px; color:#71717a;">/ month</span></div>
                        </div>
                        <ul style="padding-left:18px; font-size:13px; color:#d4d4d8; line-height:1.8;">
                            <li>Unlimited access to JENUS Ultra (Deep Thinking)</li>
                            <li>Antigravity IDE Copilot with full autonomous agent mode</li>
                            <li>High-speed generation in Images Studio</li>
                            <li>Direct WebSocket API connection to self-hosted models</li>
                        </ul>
                    </div>
                    <div class="modal-actions">
                        <button class="modal-btn" style="width:100%;" onclick="window.jenusApp.closeModal(); window.jenusApp.showToast('Subscription simulation activated!', 'success');">Upgrade Now</button>
                    </div>
                `;
                break;

            case 'help-center':
                titleText = '❓ Help Center & Shortcuts';
                contentHtml = `
                    <h3 style="font-size:14px; color:#ef4444; margin-bottom:10px;">Keyboard Shortcuts</h3>
                    <div style="display:flex; flex-direction:column; gap:8px; font-size:13px;">
                        <div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">
                            <span>Show Command Palette</span><kbd style="background:#27272a; padding:2px 6px; border-radius:4px;">Ctrl+Shift+P</kbd>
                        </div>
                        <div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">
                            <span>Quick Open File</span><kbd style="background:#27272a; padding:2px 6px; border-radius:4px;">Ctrl+P</kbd>
                        </div>
                        <div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">
                            <span>Save Current File</span><kbd style="background:#27272a; padding:2px 6px; border-radius:4px;">Ctrl+S</kbd>
                        </div>
                        <div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">
                            <span>Toggle Terminal</span><kbd style="background:#27272a; padding:2px 6px; border-radius:4px;">Ctrl+\`</kbd>
                        </div>
                        <div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">
                            <span>Toggle Primary Sidebar</span><kbd style="background:#27272a; padding:2px 6px; border-radius:4px;">Ctrl+B</kbd>
                        </div>
                    </div>
                `;
                break;

            case 'about':
                titleText = 'ℹ️ About JENUS 2.0';
                contentHtml = `
                    <div style="text-align:center; padding:12px 0;">
                        <div style="font-size:24px; font-weight:800; color:#ef4444; letter-spacing:1px; margin-bottom:4px;">JENUS 2.0</div>
                        <div style="font-size:12px; color:#71717a; margin-bottom:16px;">Antigravity AI Workspace & Integrated IDE</div>
                        <p style="font-size:13px; color:#d4d4d8; line-height:1.7;">
                            Engineered for high-velocity software creation and autonomous AI pairing. Seamlessly merges conversational models, virtual filesystems, and deep-space code execution.
                        </p>
                        <div style="margin-top:16px; padding:10px; background:#141416; border-radius:6px; font-size:12px; color:#a1a1aa;">
                            Version: 2.0.0 (Release Candidate)<br>
                            Build: 2026.09.14-Antigravity
                        </div>
                    </div>
                `;
                break;

            case 'privacy':
                titleText = '🔒 Privacy Policy';
                contentHtml = `
                    <p style="font-size:13px; line-height:1.7; color:#d4d4d8;">
                        JENUS operates on a local-first architecture. All conversation transcripts, virtual files, and workspace states are securely held on your device using HTML5 LocalStorage and client memory unless connected to your private custom API endpoint.
                    </p>
                `;
                break;

            case 'report-bug':
                titleText = '🐛 Report a Bug';
                contentHtml = `
                    <div class="modal-form-group">
                        <label class="modal-label">Bug Description</label>
                        <textarea class="modal-textarea" id="bugDesc" placeholder="Describe the issue you encountered..."></textarea>
                    </div>
                    <div class="modal-actions">
                        <button class="modal-btn" onclick="window.jenusApp.closeModal(); window.jenusApp.showToast('Bug report logged. Thank you!', 'success');">Submit Report</button>
                    </div>
                `;
                break;

            case 'downloads':
                titleText = '⬇️ Downloads JENUS';
                contentHtml = `
                    <div style="display:flex; flex-direction:column; gap:10px;">
                        <button class="modal-btn modal-btn-secondary" style="text-align:left; padding:12px;" onclick="window.jenusApp.showToast('Downloading JENUS for Windows (x64)...', 'info');">🪟 Download for Windows (.exe / installer)</button>
                        <button class="modal-btn modal-btn-secondary" style="text-align:left; padding:12px;" onclick="window.jenusApp.showToast('Downloading JENUS for macOS (Apple Silicon)...', 'info');">🍎 Download for macOS (.dmg)</button>
                        <button class="modal-btn modal-btn-secondary" style="text-align:left; padding:12px;" onclick="window.jenusApp.showToast('Downloading JENUS for Linux (AppImage)...', 'info');">🐧 Download for Linux (.AppImage)</button>
                    </div>
                `;
                break;

            case 'mcp':
                titleText = '🔌 MCP (Model Context Protocol) Plugins';
                contentHtml = `
                    <div style="font-size:13px; color:#a1a1aa; margin-bottom:14px;">Connected Tool Servers & Capabilities:</div>
                    <div style="display:flex; flex-direction:column; gap:10px;">
                        <div style="padding:10px; background:#141416; border-radius:6px; display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <div style="font-weight:600; color:#f4f4f5; font-size:13px;">Filesystem MCP</div>
                                <div style="font-size:11px; color:#71717a;">Read/write access to project directory</div>
                            </div>
                            <span style="color:#22c55e; font-size:12px; font-weight:600;">ACTIVE</span>
                        </div>
                        <div style="padding:10px; background:#141416; border-radius:6px; display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <div style="font-weight:600; color:#f4f4f5; font-size:13px;">Web Search MCP</div>
                                <div style="font-size:11px; color:#71717a;">Real-time search grounding</div>
                            </div>
                            <span style="color:#22c55e; font-size:12px; font-weight:600;">ACTIVE</span>
                        </div>
                    </div>
                `;
                break;
        }

        title.innerHTML = titleText;
        body.innerHTML = contentHtml;
        backdrop.classList.add('active');

        // Bind tabs inside settings modal if opened
        if (type === 'settings') {
            const tabs = body.querySelectorAll('#settingsTabs .modal-tab-btn');
            tabs.forEach(tab => {
                tab.addEventListener('click', () => {
                    tabs.forEach(t => t.classList.remove('active'));
                    tab.classList.add('active');
                    const target = tab.dataset.tab;
                    body.querySelectorAll('.modal-tab-content').forEach(c => c.style.display = 'none');
                    const activeContent = body.querySelector(`#tabContent_${target}`);
                    if (activeContent) activeContent.style.display = 'block';
                });
            });

            const saveBtn = body.querySelector('#saveSettingsBtn');
            if (saveBtn) {
                saveBtn.addEventListener('click', () => {
                    const endpoint = body.querySelector('#setting_aiEndpoint')?.value.trim() || '';
                    const apiKey = body.querySelector('#setting_aiApiKey')?.value.trim() || '';
                    const aiModel = body.querySelector('#setting_aiModel')?.value.trim() || '';
                    const useLiveApi = body.querySelector('#setting_useLiveApi')?.checked || false;
                    const theme = body.querySelector('#setting_theme')?.value || 'dark';
                    const customInst = body.querySelector('#setting_customInstructions')?.value.trim() || '';
                    const fontSize = parseInt(body.querySelector('#setting_fontSize')?.value) || 14;
                    const autoSave = body.querySelector('#setting_autoSave')?.checked ?? true;
                    const wordWrap = body.querySelector('#setting_wordWrap')?.checked ?? true;

                    this.settings = {
                        ...this.settings,
                        aiEndpoint: endpoint,
                        aiApiKey: apiKey,
                        aiModel: aiModel,
                        useLiveApi,
                        theme,
                        customInstructions: customInst,
                        fontSize,
                        autoSave,
                        wordWrap
                    };

                    this.saveSettingsToStorage();
                    this.loadTheme();
                    this.closeModal();
                    this.showToast('Settings saved successfully', 'success');
                });
            }

            const cancelBtn = body.querySelector('#modalCancelBtn');
            if (cancelBtn) cancelBtn.addEventListener('click', () => this.closeModal());
        }

        if (type === 'customize') {
            const saveBtn = body.querySelector('#saveCustomizeBtn');
            if (saveBtn) {
                saveBtn.addEventListener('click', () => {
                    const customInst = body.querySelector('#customizeInstructions')?.value.trim() || '';
                    this.settings.customInstructions = customInst;
                    this.saveSettingsToStorage();
                    this.closeModal();
                    this.showToast('Custom instructions updated', 'success');
                });
            }
        }
    }

    closeModal() {
        const backdrop = document.getElementById('appModalBackdrop');
        if (backdrop) backdrop.classList.remove('active');
    }

    showToast(message, type = 'info') {
        const container = document.getElementById('toastContainer');
        if (!container) return;

        const toast = document.createElement('div');
        toast.className = `toast-item toast-${type}`;
        
        let icon = 'ℹ️';
        if (type === 'success') icon = '✓';
        if (type === 'error') icon = '✕';

        toast.innerHTML = `<span style="font-weight:bold;">${icon}</span> <span>${this.escapeHtml(message)}</span>`;
        container.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateX(30px)';
            setTimeout(() => toast.remove(), 250);
        }, 3000);
    }

    /* ==========================================================
       PHASE 4 & 5: ANTIGRAVITY IDE CORE & MENUS
       ========================================================== */
    setupIdeInteractivity() {
        const ideView = document.getElementById('ideView');
        const ideAgentPanel = document.getElementById('ideAgentPanel');
        const primarySidebar = document.getElementById('idePrimarySidebar');
        const ideTerminalPanel = document.getElementById('ideTerminalPanel');

        // Window Close Button (X) -> Return to Chat View
        const ideCloseBtn = document.querySelector('#ideView .window-close');
        if (ideCloseBtn) {
            ideCloseBtn.addEventListener('click', () => this.showChatView());
        }

        // Window Maximize
        const windowMaxBtn = document.querySelector('#ideView .window-maximize');
        if (windowMaxBtn) {
            windowMaxBtn.addEventListener('click', () => {
                if (!document.fullscreenElement) {
                    document.documentElement.requestFullscreen().catch(() => {});
                } else {
                    document.exitFullscreen().catch(() => {});
                }
            });
        }

        // Titlebar toggle buttons
        const idePrimarySidebarBtn = document.querySelector('#ideView .titlebar-btn[title="Toggle Primary Side Bar (Ctrl+B)"]');
        const ideBottomPanelBtn = document.querySelector('#ideView .titlebar-btn[title="Toggle Bottom Panel (Ctrl+J)"]');
        const ideSecondarySidebarBtn = document.querySelector('#ideView .titlebar-btn[title="Toggle Secondary Side Bar (Ctrl+Alt+B)"]');

        if (idePrimarySidebarBtn && primarySidebar) {
            idePrimarySidebarBtn.addEventListener('click', () => {
                primarySidebar.style.display = (primarySidebar.style.display === 'none') ? 'flex' : 'none';
            });
        }

        if (ideBottomPanelBtn && ideTerminalPanel) {
            ideBottomPanelBtn.addEventListener('click', () => {
                ideTerminalPanel.style.display = (ideTerminalPanel.style.display === 'none') ? 'flex' : 'none';
                if (ideTerminalPanel.style.display === 'flex') {
                    document.getElementById('terminalInput')?.focus();
                }
            });
        }

        if (ideSecondarySidebarBtn && ideAgentPanel) {
            ideSecondarySidebarBtn.addEventListener('click', () => {
                ideAgentPanel.style.display = (ideAgentPanel.style.display === 'none') ? 'flex' : 'none';
            });
        }

        // Agent panel controls
        const agentPanelCloseBtn = document.getElementById('closeIdeAgentPanelBtn');
        if (agentPanelCloseBtn && ideAgentPanel) {
            agentPanelCloseBtn.addEventListener('click', () => ideAgentPanel.style.display = 'none');
        }

        const ideNewChatBtn = document.querySelector('#ideAgentPanel button[title="New Chat"]');
        if (ideNewChatBtn) {
            ideNewChatBtn.addEventListener('click', () => {
                const hist = document.getElementById('ideAgentHistory');
                if (hist) hist.innerHTML = '';
                this.showToast('Copilot session reset', 'info');
            });
        }

        const ideHistoryBtn = document.querySelector('#ideAgentPanel button[title="History"]');
        const ideHistorySearchBox = document.getElementById('ideAgentHistorySearch');
        const ideHistorySearchInput = document.getElementById('ideAgentHistorySearchInput');
        if (ideHistoryBtn && ideHistorySearchBox) {
            ideHistoryBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const isHidden = ideHistorySearchBox.style.display === 'none';
                ideHistorySearchBox.style.display = isHidden ? 'block' : 'none';
                if (isHidden && ideHistorySearchInput) {
                    ideHistorySearchInput.focus();
                }
            });
        }
        if (ideHistorySearchInput) {
            ideHistorySearchInput.addEventListener('input', () => {
                const q = ideHistorySearchInput.value.toLowerCase().trim();
                const hist = document.getElementById('ideAgentHistory');
                if (!hist) return;
                hist.querySelectorAll('.agent-bubble').forEach(b => {
                    b.style.display = (!q || b.textContent.toLowerCase().includes(q)) ? '' : 'none';
                });
            });
        }

        // Options dropdown in Agent Panel
        const ideOptionsBtn = document.getElementById('ideOptionsBtn');
        const ideOptionsDropdown = document.getElementById('ideOptionsDropdown');
        if (ideOptionsBtn && ideOptionsDropdown) {
            ideOptionsBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                ideOptionsDropdown.classList.toggle('active');
            });
            document.addEventListener('click', () => ideOptionsDropdown.classList.remove('active'));

            ideOptionsDropdown.querySelectorAll('.dropdown-item').forEach(item => {
                item.addEventListener('click', () => {
                    const text = item.textContent.trim();
                    ideOptionsDropdown.classList.remove('active');
                    if (text.includes('Customize')) this.openModal('customize');
                    else if (text.includes('MCP')) this.openModal('mcp');
                    else if (text.includes('Export')) {
                        const hist = document.getElementById('ideAgentHistory')?.innerText || '';
                        const blob = new Blob([hist], { type: 'text/plain' });
                        const a = document.createElement('a');
                        a.href = URL.createObjectURL(blob);
                        a.download = 'jenus-session.txt';
                        a.click();
                        this.showToast('Session exported', 'success');
                    }
                });
            });
        }

        // Attach Dropdown Items (Media, Mention)
        const attachDropdown = document.querySelector('.ide-attach-dropdown');
        const attachMediaBtn = document.querySelector('.attach-item-media');
        const attachMentionBtn = document.querySelector('.attach-item-mention');
        const agentTextarea = document.querySelector('#ideAgentPanel .agent-textarea');
        if (attachMediaBtn && agentTextarea) {
            attachMediaBtn.addEventListener('click', () => {
                if (attachDropdown) attachDropdown.style.display = 'none';
                const fileInput = document.createElement('input');
                fileInput.type = 'file';
                fileInput.accept = 'image/*,video/*,audio/*';
                fileInput.onchange = () => {
                    if (fileInput.files.length > 0) {
                        const file = fileInput.files[0];
                        agentTextarea.value = (agentTextarea.value ? agentTextarea.value + ' ' : '') + `[Media: ${file.name}]`;
                        agentTextarea.focus();
                        this.showToast(`Attached ${file.name}`, 'info');
                    }
                };
                fileInput.click();
            });
        }
        if (attachMentionBtn && agentTextarea) {
            attachMentionBtn.addEventListener('click', () => {
                if (attachDropdown) attachDropdown.style.display = 'none';
                agentTextarea.value = (agentTextarea.value ? agentTextarea.value + ' ' : '') + '@';
                agentTextarea.focus();
            });
        }

        // Agent Chat in IDE
        const agentSendBtn = document.querySelector('#ideAgentPanel .agent-send-square-btn');
        const agentHistory = document.getElementById('ideAgentHistory');

        const sendAgentMessage = () => {
            if (!agentTextarea) return;
            const text = agentTextarea.value.trim();
            if (!text) return;
            agentTextarea.value = '';

            // User bubble
            const userBubble = document.createElement('div');
            userBubble.className = 'agent-bubble user-bubble';
            userBubble.style.cssText = 'align-self:flex-end; background:#27272a; color:#f4f4f5; padding:8px 12px; border-radius:8px; font-size:13px; max-width:90%; line-height:1.5; margin-bottom:8px;';
            userBubble.textContent = text;
            agentHistory.appendChild(userBubble);
            agentHistory.scrollTop = agentHistory.scrollHeight;

            // Assistant response
            setTimeout(() => {
                const asst = document.createElement('div');
                asst.className = 'agent-bubble assistant-bubble';
                asst.style.cssText = 'align-self:flex-start; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); color:#f4f4f5; padding:10px 12px; border-radius:8px; font-size:13px; max-width:95%; line-height:1.5; margin-bottom:8px;';
                asst.innerHTML = `
                    <div style="font-size:11px; color:#ef4444; font-weight:700; margin-bottom:4px; display:flex; align-items:center; gap:4px;">⚡ JENUS</div>
                    <div>Analyzing <code>${this.activeTab || 'workspace'}</code>. Suggesting optimized implementation:</div>
                    <pre style="background:#0c0c0e; padding:8px; border-radius:4px; margin:6px 0; font-family:monospace; font-size:11px; color:#38bdf8;">// Auto-generated snippet for ${this.activeTab}
export function solve() {
    return true;
}</pre>
                `;
                agentHistory.appendChild(asst);
                agentHistory.scrollTop = agentHistory.scrollHeight;
            }, 600);
        };

        if (agentSendBtn && agentTextarea) {
            agentSendBtn.addEventListener('click', sendAgentMessage);
            agentTextarea.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendAgentMessage();
                }
            });
        }

        const agentVoiceBtn = document.querySelector('#ideAgentPanel .voice-btn');
        if (agentVoiceBtn && agentTextarea) {
            agentVoiceBtn.addEventListener('click', (e) => {
                this.toggleVoiceInput(agentTextarea, e.currentTarget);
            });
        }

        // Hero shortcuts clicks
        document.querySelectorAll('.ide-shortcuts-box .shortcut-row').forEach(row => {
            row.addEventListener('click', () => {
                const action = row.dataset.action;
                if (action === 'commands') this.openCommandPalette();
                else if (action === 'file') this.openCommandPalette('file');
                else if (action === 'search') this.activateActivityPanel('search');
                else if (action === 'terminal') {
                    if (ideTerminalPanel) {
                        ideTerminalPanel.style.display = (ideTerminalPanel.style.display === 'none') ? 'flex' : 'none';
                        if (ideTerminalPanel.style.display === 'flex') document.getElementById('terminalInput')?.focus();
                    }
                }
            });
        });

        // Top Menus: File, Edit, View, Selection, Go, Run, Terminal, Help
        this.setupTopMenuActions();

        // Keyboard Shortcuts Handler for IDE
        document.addEventListener('keydown', (e) => {
            const isCtrl = e.ctrlKey || e.metaKey;

            // Ctrl+S -> Save active file
            if (isCtrl && e.key === 's') {
                e.preventDefault();
                this.saveCurrentFile();
            }

            // Ctrl+O -> Open local file
            if (isCtrl && e.key === 'o' && !e.shiftKey) {
                e.preventDefault();
                this.openUserFile();
            }

            // Ctrl+N -> New text file
            if (isCtrl && e.key === 'n' && !e.shiftKey) {
                e.preventDefault();
                this.newTextFile();
            }

            // Ctrl+Shift+P -> Command palette
            if (isCtrl && e.shiftKey && (e.key === 'P' || e.key === 'p')) {
                e.preventDefault();
                this.openCommandPalette();
            }

            // Ctrl+P -> Quick open file
            if (isCtrl && !e.shiftKey && (e.key === 'p' || e.key === 'P')) {
                e.preventDefault();
                this.openCommandPalette('file');
            }

            // Ctrl+B -> Toggle Primary Sidebar
            if (isCtrl && (e.key === 'b' || e.key === 'B') && !e.altKey) {
                e.preventDefault();
                if (primarySidebar) {
                    primarySidebar.style.display = (primarySidebar.style.display === 'none') ? 'flex' : 'none';
                }
            }

            // Ctrl+` -> Toggle Terminal
            if (isCtrl && e.key === '`') {
                e.preventDefault();
                if (ideTerminalPanel) {
                    ideTerminalPanel.style.display = (ideTerminalPanel.style.display === 'none') ? 'flex' : 'none';
                    if (ideTerminalPanel.style.display === 'flex') document.getElementById('terminalInput')?.focus();
                }
            }

            // Ctrl+F -> Editor find
            if (isCtrl && (e.key === 'f' || e.key === 'F') && !e.shiftKey) {
                const findBar = document.getElementById('editorFindBar');
                if (findBar && document.getElementById('ideView')?.classList.contains('active')) {
                    e.preventDefault();
                    findBar.style.display = (findBar.style.display === 'none') ? 'flex' : 'none';
                    if (findBar.style.display === 'flex') {
                        document.getElementById('editorFindInput')?.focus();
                    }
                }
            }
        });

        // Activity bar icons
        const activityItems = document.querySelectorAll('.ide-activity-bar .activity-item');
        activityItems.forEach(item => {
            item.addEventListener('click', () => {
                const panel = item.dataset.panel;
                if (!panel) return;
                this.activateActivityPanel(panel, item);
            });
        });

        // Find & Replace mini bar bindings
        this.setupFindBar();
    }

    setupTopMenuActions() {
        const ideMenuItems = document.querySelectorAll('.menu-item-container');
        let isAnyMenuOpen = false;

        ideMenuItems.forEach(item => {
            const button = item.querySelector('.menu-item');
            const dropdown = item.querySelector('.ide-top-menu-dropdown');

            if (button && dropdown) {
                button.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const isOpen = dropdown.classList.contains('active');
                    document.querySelectorAll('.ide-top-menu-dropdown.active').forEach(d => d.classList.remove('active'));

                    if (!isOpen) {
                        dropdown.classList.add('active');
                        isAnyMenuOpen = true;
                    } else {
                        isAnyMenuOpen = false;
                    }
                });

                item.addEventListener('mouseenter', () => {
                    if (isAnyMenuOpen) {
                        document.querySelectorAll('.ide-top-menu-dropdown.active').forEach(d => d.classList.remove('active'));
                        dropdown.classList.add('active');
                    }
                });
            }
        });

        document.addEventListener('click', (e) => {
            if (!e.target.closest('.menu-item-container')) {
                document.querySelectorAll('.ide-top-menu-dropdown.active').forEach(d => d.classList.remove('active'));
                document.querySelectorAll('.ide-menu-has-submenu.submenu-pinned').forEach(s => s.classList.remove('submenu-pinned'));
                isAnyMenuOpen = false;
            }
        });

        // Submenu click-to-pin/lock toggle
        document.querySelectorAll('.ide-menu-has-submenu').forEach(subItem => {
            subItem.addEventListener('click', (e) => {
                e.stopPropagation();
                const isPinned = subItem.classList.contains('submenu-pinned');
                subItem.parentElement?.querySelectorAll('.ide-menu-has-submenu.submenu-pinned').forEach(s => {
                    if (s !== subItem) s.classList.remove('submenu-pinned');
                });
                if (!isPinned) {
                    subItem.classList.add('submenu-pinned');
                } else {
                    subItem.classList.remove('submenu-pinned');
                }
            });
        });

        // Bind all click actions inside IDE top menu dropdowns
        document.querySelectorAll('.ide-top-menu-dropdown .ide-menu-item').forEach(menuItem => {
            if (menuItem.classList.contains('ide-menu-has-submenu')) return;

            menuItem.addEventListener('click', (e) => {
                e.stopPropagation();
                const rawText = menuItem.querySelector('span:first-child')?.textContent || '';
                const cleanCommand = rawText.replace(/^[✓\s]+/, '').trim();

                const parentSubmenu = menuItem.closest('.ide-submenu-dropdown');
                const parentCategory = parentSubmenu ? parentSubmenu.parentElement?.querySelector('span:first-child')?.textContent.replace(/^[✓\s]+/, '').trim() : '';

                // Handle commands
                this.executeMenuCommand(cleanCommand, menuItem, parentCategory);

                // If not in a submenu or if requested, close menus
                if (!parentSubmenu) {
                    document.querySelectorAll('.ide-top-menu-dropdown.active').forEach(d => d.classList.remove('active'));
                    document.querySelectorAll('.ide-menu-has-submenu.submenu-pinned').forEach(s => s.classList.remove('submenu-pinned'));
                    isAnyMenuOpen = false;
                }
            });
        });
    }

    toggleSubmenuRadio(item) {
        const parentSubmenu = item.closest('.ide-submenu-dropdown');
        if (parentSubmenu) {
            parentSubmenu.querySelectorAll('.ide-menu-item').forEach(el => {
                const s = el.querySelector('span:first-child');
                if (s) {
                    s.textContent = s.textContent.replace(/^[✓\s]+/, '').trim();
                }
            });
            const currentSpan = item.querySelector('span:first-child');
            if (currentSpan) {
                currentSpan.textContent = '✓ ' + currentSpan.textContent.replace(/^[✓\s]+/, '').trim();
            }
        }
    }

    toggleMenuCheckmark(item, forceState = null) {
        const span = item?.querySelector('span:first-child');
        if (!span) return false;
        const hasCheck = span.textContent.includes('✓');
        const newState = forceState !== null ? forceState : !hasCheck;
        const clean = span.textContent.replace(/^[✓\s]+/, '').trim();
        span.textContent = newState ? `✓ ${clean}` : clean;
        return newState;
    }

    setPanelPosition(pos) {
        const panel = document.getElementById('ideTerminalPanel');
        const ideContainer = document.querySelector('.ide-container');
        const centerWorkspace = document.getElementById('ideCenterWorkspace');
        const appShell = document.querySelector('.ide-app-shell');
        const statusbar = document.querySelector('.ide-statusbar');
        if (!panel) return;

        panel.style.display = 'flex';

        if (pos === 'Left') {
            panel.style.width = '320px';
            panel.style.height = '100%';
            panel.style.borderTop = 'none';
            panel.style.borderRight = '1px solid rgba(255,255,255,0.07)';
            panel.style.borderLeft = 'none';
            panel.style.borderBottom = 'none';
            panel.style.order = '2';
            if (ideContainer) ideContainer.appendChild(panel);
        } else if (pos === 'Right') {
            panel.style.width = '320px';
            panel.style.height = '100%';
            panel.style.borderTop = 'none';
            panel.style.borderLeft = '1px solid rgba(255,255,255,0.07)';
            panel.style.borderRight = 'none';
            panel.style.borderBottom = 'none';
            panel.style.order = '4';
            if (ideContainer) ideContainer.appendChild(panel);
        } else if (pos === 'Top') {
            panel.style.width = '100%';
            panel.style.height = '200px';
            panel.style.borderTop = 'none';
            panel.style.borderBottom = '1px solid rgba(255,255,255,0.07)';
            panel.style.borderLeft = 'none';
            panel.style.borderRight = 'none';
            if (centerWorkspace) centerWorkspace.insertBefore(panel, centerWorkspace.firstChild);
        } else {
            panel.style.width = '100%';
            panel.style.height = '200px';
            panel.style.borderTop = '1px solid rgba(255,255,255,0.07)';
            panel.style.borderBottom = 'none';
            panel.style.borderLeft = 'none';
            panel.style.borderRight = 'none';
            if (appShell && statusbar) appShell.insertBefore(panel, statusbar);
        }
    }

    setActivityBarPosition(pos) {
        const ideContainer = document.querySelector('.ide-container');
        if (!ideContainer) return;

        ideContainer.classList.remove('activity-bar-hidden', 'activity-bar-bottom');
        if (pos === 'Hidden') {
            ideContainer.classList.add('activity-bar-hidden');
        } else if (pos === 'Bottom' || pos === 'Top') {
            ideContainer.classList.add('activity-bar-bottom');
        }
    }

    executeMenuCommand(command, menuItem = null, parentCategory = '') {
        const primarySidebar = document.getElementById('idePrimarySidebar');
        const ideTerminalPanel = document.getElementById('ideTerminalPanel');
        const ideAgentPanel = document.getElementById('ideAgentPanel');
        const ideContainer = document.querySelector('.ide-container');
        const editorTabsBar = document.getElementById('editorTabsBar');
        const editorBreadcrumbs = document.getElementById('editorBreadcrumbs');
        const menubar = document.querySelector('.ide-top-menubar');
        const statusbar = document.querySelector('.ide-statusbar');

        // Submenu radio categories
        if (parentCategory === 'Activity Bar Position') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            this.setActivityBarPosition(command);
            return;
        }
        if (parentCategory === 'Secondary Activity Bar Position') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            return;
        }
        if (parentCategory === 'Panel Position') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            this.setPanelPosition(command);
            return;
        }
        if (parentCategory === 'Align Panel') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            return;
        }
        if (parentCategory === 'Tab Bar') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            if (editorTabsBar) {
                if (command === 'Hidden') editorTabsBar.classList.add('tabs-hidden');
                else editorTabsBar.classList.remove('tabs-hidden');
            }
            return;
        }
        if (parentCategory === 'Editor Actions Position') {
            if (menuItem) this.toggleSubmenuRadio(menuItem);
            return;
        }
        if (parentCategory === 'Editor Layout') {
            this.showToast(`Layout: ${command}`, 'info');
            return;
        }

        switch (command) {
            // File menu
            case 'New Text File':
                this.newTextFile();
                break;
            case 'Open File...':
                this.openUserFile();
                break;
            case 'Open Folder...':
                this.openUserFolder();
                break;
            case 'Save':
                this.saveCurrentFile();
                break;
            case 'Save As...':
                this.saveAsCurrentFile();
                break;
            case 'Save All':
                this.saveAllFiles();
                break;
            case 'Auto Save':
                this.settings.autoSave = !this.settings.autoSave;
                this.saveSettingsToStorage();
                this.showToast(`Auto Save: ${this.settings.autoSave ? 'ON' : 'OFF'}`, 'info');
                break;
            case 'Close Editor':
                if (this.activeTab) this.closeIdeFile(this.activeTab);
                break;
            case 'Close Window':
            case 'Exit':
                this.showChatView();
                break;
            case 'Reopen Closed Editor':
                this.reopenClosedEditor();
                break;

            // Edit menu
            case 'Undo':
            case 'Redo':
            case 'Cut':
            case 'Copy':
            case 'Paste':
                this.showToast(`Action: ${command}`, 'info');
                break;
            case 'Find':
                const findBar = document.getElementById('editorFindBar');
                if (findBar) {
                    findBar.style.display = 'flex';
                    document.getElementById('editorFindInput')?.focus();
                }
                break;
            case 'Replace':
                const fb = document.getElementById('editorFindBar');
                if (fb) {
                    fb.style.display = 'flex';
                    document.getElementById('editorReplaceInput')?.focus();
                }
                break;

            // View & Appearance menu
            case 'Command Palette...':
                this.openCommandPalette();
                break;
            case 'Open View...':
                this.openCommandPalette('View:');
                break;
            case 'Primary Side Bar':
                if (primarySidebar) {
                    const isVisible = primarySidebar.style.display !== 'none';
                    primarySidebar.style.display = isVisible ? 'none' : 'flex';
                    if (menuItem) this.toggleMenuCheckmark(menuItem, !isVisible);
                }
                break;
            case 'Secondary Side Bar':
                if (ideAgentPanel) {
                    const isVisible = ideAgentPanel.style.display !== 'none';
                    ideAgentPanel.style.display = isVisible ? 'none' : 'flex';
                    if (menuItem) this.toggleMenuCheckmark(menuItem, !isVisible);
                }
                break;
            case 'Menu Bar':
                if (menubar) {
                    const isVisible = menubar.style.display !== 'none';
                    menubar.style.display = isVisible ? 'none' : 'flex';
                    if (menuItem) this.toggleMenuCheckmark(menuItem, !isVisible);
                }
                break;
            case 'Status Bar':
                if (statusbar) {
                    const isVisible = statusbar.style.display !== 'none';
                    statusbar.style.display = isVisible ? 'none' : 'flex';
                    if (menuItem) this.toggleMenuCheckmark(menuItem, !isVisible);
                }
                break;
            case 'Panel':
            case 'Terminal':
                if (ideTerminalPanel) {
                    const isVisible = ideTerminalPanel.style.display !== 'none';
                    ideTerminalPanel.style.display = isVisible ? 'none' : 'flex';
                    if (ideTerminalPanel.style.display === 'flex') document.getElementById('terminalInput')?.focus();
                }
                break;
            case 'Move Primary Side Bar Right':
            case 'Move Primary Side Bar Left':
                if (ideContainer) {
                    const isRight = ideContainer.classList.toggle('sidebar-right');
                    const span = menuItem?.querySelector('span:first-child');
                    if (span) span.textContent = isRight ? 'Move Primary Side Bar Left' : 'Move Primary Side Bar Right';
                }
                break;
            case 'Zen Mode':
                if (ideContainer) {
                    const isZen = ideContainer.classList.toggle('ide-zen-mode');
                    this.showToast(isZen ? 'Entered Zen Mode (Click again to exit)' : 'Exited Zen Mode', 'info');
                }
                break;
            case 'Centered Layout':
                const workspace = document.getElementById('ideCenterWorkspace');
                if (workspace) {
                    const isCentered = workspace.classList.toggle('centered-layout');
                    if (menuItem) this.toggleMenuCheckmark(menuItem, isCentered);
                }
                break;
            case 'Breadcrumbs':
                if (editorBreadcrumbs) {
                    const isHidden = editorBreadcrumbs.classList.toggle('breadcrumbs-hidden');
                    if (menuItem) this.toggleMenuCheckmark(menuItem, !isHidden);
                }
                break;
            case 'Minimap':
            case 'Sticky Scroll':
            case 'Render Whitespace':
            case 'Render Control Characters':
                if (menuItem) this.toggleMenuCheckmark(menuItem);
                break;
            case 'Full Screen':
                if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
                else document.exitFullscreen().catch(() => {});
                break;
            case 'Zoom In':
                this.settings.zoomLevel = Math.min((this.settings.zoomLevel || 100) + 10, 150);
                document.body.style.zoom = (this.settings.zoomLevel / 100);
                this.showToast(`Zoom: ${this.settings.zoomLevel}%`, 'info');
                break;
            case 'Zoom Out':
                this.settings.zoomLevel = Math.max((this.settings.zoomLevel || 100) - 10, 70);
                document.body.style.zoom = (this.settings.zoomLevel / 100);
                this.showToast(`Zoom: ${this.settings.zoomLevel}%`, 'info');
                break;
            case 'Reset Zoom':
                this.settings.zoomLevel = 100;
                document.body.style.zoom = '1';
                this.showToast('Zoom reset to 100%', 'info');
                break;

            // Activity Panels
            case 'Explorer':
            case 'Search':
            case 'Source Control':
            case 'Run and Debug':
            case 'Extensions':
                const panelMap = {
                    'Explorer': 'explorer',
                    'Search': 'search',
                    'Source Control': 'git',
                    'Run and Debug': 'debug',
                    'Extensions': 'extensions'
                };
                const panelType = panelMap[command] || 'explorer';
                const activityBtn = document.querySelector(`.activity-item[data-panel="${panelType}"]`);
                this.activateActivityPanel(panelType, activityBtn);
                break;

            // Terminal tabs
            case 'Output':
            case 'Debug Console':
            case 'Problems':
                if (ideTerminalPanel) ideTerminalPanel.style.display = 'flex';
                const tabMap = { 'Output': 'output', 'Debug Console': 'debug', 'Problems': 'problems' };
                this.switchTerminalTab(tabMap[command] || 'terminal');
                break;
            case 'New Terminal':
                if (ideTerminalPanel) ideTerminalPanel.style.display = 'flex';
                this.switchTerminalTab('terminal');
                document.getElementById('terminalInput')?.focus();
                break;

            // Help menu
            case 'Welcome':
                this.activeTab = null;
                this.renderIdeEditor();
                break;
            case 'About':
                this.openModal('about');
                break;
            case 'Keyboard Shortcuts Reference':
                this.openModal('help-center');
                break;

            default:
                break;
        }
    }

    activateActivityPanel(panel, itemEl) {
        const primarySidebar = document.getElementById('idePrimarySidebar');
        const ideTerminalPanel = document.getElementById('ideTerminalPanel');
        const sidebarTitle = document.getElementById('ideSidebarTitle');
        const sidebarContent = document.getElementById('ideSidebarContent');

        if (panel === 'terminal') {
            if (ideTerminalPanel) {
                ideTerminalPanel.style.display = (ideTerminalPanel.style.display === 'none') ? 'flex' : 'none';
                if (ideTerminalPanel.style.display === 'flex') document.getElementById('terminalInput')?.focus();
            }
            return;
        }

        // TOGGLE: If clicking the currently active sidebar icon and the sidebar is currently open, close it!
        if (itemEl && itemEl.classList.contains('active') && primarySidebar && primarySidebar.style.display !== 'none') {
            primarySidebar.style.display = 'none';
            itemEl.classList.remove('active');
            this.currentActivityPanel = null;
            return;
        }

        document.querySelectorAll('.ide-activity-bar .activity-item').forEach(i => i.classList.remove('active'));
        if (itemEl) itemEl.classList.add('active');
        this.currentActivityPanel = panel;

        if (primarySidebar) {
            primarySidebar.style.display = 'flex';
            if (sidebarTitle) sidebarTitle.textContent = panel.toUpperCase();

            if (panel === 'explorer') {
                this.renderFileTree();
            } else if (panel === 'search') {
                sidebarContent.innerHTML = `
                    <div style="padding:12px;">
                        <input type="text" id="ideSearchInFilesInput" placeholder="Search across files..." style="width:100%; background:#141416; border:1px solid rgba(255,255,255,0.12); border-radius:4px; padding:6px 10px; color:#fff; font-size:12px; outline:none; box-sizing:border-box;">
                        <div id="ideSearchResults" style="margin-top:10px; font-size:12px; color:#a1a1aa;"></div>
                    </div>
                `;
                const sInput = document.getElementById('ideSearchInFilesInput');
                const sResults = document.getElementById('ideSearchResults');
                if (sInput && sResults) {
                    sInput.focus();
                    sInput.addEventListener('focus', () => { sInput.style.borderColor = '#ef4444'; sInput.style.boxShadow = '0 0 0 1px #ef4444'; });
                    sInput.addEventListener('blur', () => { sInput.style.borderColor = 'rgba(255,255,255,0.12)'; sInput.style.boxShadow = 'none'; });
                    sInput.addEventListener('input', () => {
                        const q = sInput.value.toLowerCase().trim();
                        if (!q) { sResults.innerHTML = ''; return; }
                        let matchHtml = '';
                        Object.keys(this.ideFiles).forEach(fName => {
                            const f = this.ideFiles[fName];
                            const lines = f.content.split('\n');
                            lines.forEach((line, idx) => {
                                if (line.toLowerCase().includes(q)) {
                                    matchHtml += `
                                        <div class="search-match-item" style="padding:4px 6px; border-radius:4px; cursor:pointer; margin-bottom:2px;" onclick="window.jenusApp.openIdeFile('${fName}')">
                                            <div style="color:#ef4444; font-weight:600;">${fName} : line ${idx + 1}</div>
                                            <div style="color:#d4d4d8; font-family:monospace; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${window.jenusApp.escapeHtml(line.trim())}</div>
                                        </div>
                                    `;
                                }
                            });
                        });
                        sResults.innerHTML = matchHtml || '<div style="color:#71717a;">No results found</div>';
                    });
                }
            } else if (panel === 'git') {
                const files = Object.keys(this.ideFiles);
                if (files.length === 0) {
                    // No folder open — show VS Code-style Git empty state
                    sidebarContent.innerHTML = `
                        <div style="padding:16px; font-size:12px; color:#a1a1aa; line-height:1.6;">
                            <div style="font-size:11px; font-weight:700; color:#ef4444; text-transform:uppercase; margin-bottom:12px; letter-spacing:0.05em;">SOURCE CONTROL</div>
                            <p style="margin-bottom:14px;">The folder currently open doesn't have a Git repository. You can initialize a repository which will enable source control features powered by Git.</p>
                            <button class="ide-sidebar-action-btn" id="gitInitBtn" style="width:100%; margin:0 0 12px 0; background:#ef4444; color:#fff; font-weight:600; padding:8px;">Initialize Repository</button>
                            <p style="margin-bottom:14px;">You can directly publish this folder to a JENUS repository. Once published, you'll have access to source control features powered by Git and JENUS.</p>
                            <button class="ide-sidebar-action-btn" id="gitPublishBtn" style="width:100%; margin:0; background:transparent; border:1px solid #ef4444; color:#ef4444; font-weight:600; padding:8px; border-radius:4px; cursor:pointer;">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="margin-right:4px; vertical-align:middle;"><circle cx="12" cy="12" r="10"/><path d="M12 8v8M8 12l4-4 4 4"/></svg>
                                Publish to JENUS
                            </button>
                        </div>
                    `;
                    document.getElementById('gitInitBtn')?.addEventListener('click', () => {
                        this.showToast('Git repository initialized in workspace', 'success');
                        this.openUserFolder();
                    });
                    document.getElementById('gitPublishBtn')?.addEventListener('click', () => {
                        this.showToast('Connect a folder to publish to JENUS', 'info');
                    });
                } else {
                    const changed = Array.from(this.unsavedFiles);
                    if (changed.length === 0) {
                        sidebarContent.innerHTML = `
                            <div style="padding:12px;">
                                <div style="font-size:11px; color:#ef4444; font-weight:700; text-transform:uppercase; margin-bottom:10px;">SOURCE CONTROL — GIT</div>
                                <div style="font-size:12px; color:#22c55e; display:flex; align-items:center; gap:6px; padding:8px; background:#141416; border-radius:4px;">
                                    <span style="width:8px;height:8px;border-radius:50%;background:#22c55e;display:inline-block;"></span>
                                    Working tree clean — no changes
                                </div>
                                <div style="font-size:11px; color:#71717a; margin-top:8px;">Branch: main &nbsp;|&nbsp; ${this.escapeHtml(this.currentWorkspaceName || 'workspace')}</div>
                            </div>
                        `;
                    } else {
                        sidebarContent.innerHTML = `
                            <div style="padding:12px;">
                                <div style="font-size:11px; color:#ef4444; font-weight:700; text-transform:uppercase; margin-bottom:6px;">SOURCE CONTROL — GIT (main*)</div>
                                <input type="text" id="gitCommitMsg" placeholder="Commit message (Enter to commit)" style="width:100%; background:#141416; border:1px solid rgba(255,255,255,0.12); border-radius:4px; padding:6px 10px; color:#fff; font-size:12px; outline:none; box-sizing:border-box; margin-bottom:8px;">
                                <button class="ide-sidebar-action-btn" id="gitCommitBtn" style="width:100%; margin:0 0 10px 0; background:#ef4444; color:#fff;">Commit &amp; Push to main</button>
                                <div style="margin-top:8px; font-size:12px; color:#71717a; margin-bottom:6px;">Changes (${changed.length}):</div>
                                ${changed.map(f => `<div style="font-size:12px; color:#4ade80; padding:4px 0; display:flex; align-items:center; gap:6px;"><span style="color:#f59e0b; font-weight:bold;">M</span> ${this.escapeHtml(f)}</div>`).join('')}
                            </div>
                        `;
                        const commitBtn = document.getElementById('gitCommitBtn');
                        const commitMsg = document.getElementById('gitCommitMsg');
                        if (commitBtn) {
                            commitBtn.addEventListener('click', () => {
                                const msg = commitMsg?.value || 'Update files';
                                this.unsavedFiles.clear();
                                this.activateActivityPanel('git', itemEl);
                                this.showToast(`Committed to main: "${msg}"`, 'success');
                            });
                        }
                    }
                }
            } else if (panel === 'run') {
                const files = Object.keys(this.ideFiles);
                if (files.length === 0) {
                    sidebarContent.innerHTML = `
                        <div style="padding:16px; text-align:center;">
                            <div style="font-size:11px; font-weight:700; color:#71717a; text-transform:uppercase; margin-bottom:12px;">RUN AND DEBUG</div>
                            <p style="color:#a1a1aa; font-size:12px; line-height:1.5; margin-bottom:16px;">Open a folder to configure launch environments and debuggers.</p>
                            <button class="ide-sidebar-action-btn" style="width:100%; margin:0; background:transparent; border:1px solid #ef4444; color:#ef4444; padding:8px 14px; border-radius:4px; font-weight:600; cursor:pointer;" onclick="window.jenusApp.openUserFolder()">Open Folder</button>
                        </div>
                    `;
                } else {
                    sidebarContent.innerHTML = `
                        <div style="padding:12px;">
                            <div style="font-size:11px; color:#ef4444; font-weight:700; text-transform:uppercase; margin-bottom:10px;">RUN AND DEBUG</div>
                            <div style="font-size:12px; color:#a1a1aa; margin-bottom:12px;">Run active file in Node.js runtime:</div>
                            <button class="ide-sidebar-action-btn" id="runActiveFileBtn" style="width:100%; margin-bottom:8px; background:#ef4444; color:#fff;">&#9654; Run Active File</button>
                            <button class="ide-sidebar-action-btn" style="background:transparent; border:1px solid rgba(255,255,255,0.15); color:#a1a1aa; width:100%;" onclick="window.jenusApp.openModal('help-center')">Configure Debugger...</button>
                        </div>
                    `;
                    document.getElementById('runActiveFileBtn')?.addEventListener('click', () => {
                        this.executeTerminalCommand(`node ${this.activeTab || 'app.js'}`);
                        const tp = document.getElementById('ideTerminalPanel');
                        if (tp) tp.style.display = 'flex';
                    });
                }
            } else if (panel === 'remote') {
                // JENUS Remote Explorer — always show remote targets with JENUS branding
                const wsName = this.escapeHtml(this.currentWorkspaceName || '');
                sidebarContent.innerHTML = `
                    <div style="padding:0;">
                        <!-- Remote Targets Section -->
                        <div id="remoteDevSection" style="margin-bottom:2px;">
                            <div style="display:flex; align-items:center; justify-content:space-between; padding:6px 14px; cursor:pointer; user-select:none;" id="remoteDevToggle">
                                <span style="font-size:11px; font-weight:700; color:#a1a1aa; text-transform:uppercase; letter-spacing:0.06em;">Dev Environments</span>
                                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" id="remoteDevCaret" style="transition:transform 0.2s;"><polyline points="6 9 12 15 18 9"/></svg>
                            </div>
                            <div id="remoteDevContent" style="padding:0 14px 8px;">
                                <div style="font-size:12px; color:#71717a; padding:6px 0;">No Dev Environments</div>
                                <button class="ide-sidebar-action-btn" style="background:#ef4444; color:#fff; border:none; padding:6px 10px; border-radius:4px; font-size:11px; cursor:pointer; margin-top:4px;" onclick="window.jenusApp.showToast('Create Dev Environment — coming soon', \'info\')">Create New Dev Environment</button>
                            </div>
                        </div>
                        <!-- SSH Section -->
                        <div id="remoteSshSection" style="margin-bottom:2px;">
                            <div style="display:flex; align-items:center; justify-content:space-between; padding:6px 14px; cursor:pointer; user-select:none;" id="remoteSshToggle">
                                <span style="font-size:11px; font-weight:700; color:#a1a1aa; text-transform:uppercase; letter-spacing:0.06em;">SSH</span>
                                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" id="remoteSshCaret" style="transition:transform 0.2s;"><polyline points="6 9 12 15 18 9"/></svg>
                            </div>
                            <div id="remoteSshContent" style="padding:0 14px 8px;">
                                <div style="font-size:12px; color:#71717a; padding:6px 0;">No SSH targets configured.</div>
                                <div style="font-size:11px; color:#ef4444; margin-top:2px; cursor:pointer;" onclick="window.jenusApp.showToast('Add SSH target in settings', \'info\')">+ Add New SSH Host...</div>
                            </div>
                        </div>
                        <!-- WSL Section -->
                        <div id="remoteWslSection" style="margin-bottom:2px;">
                            <div style="display:flex; align-items:center; justify-content:space-between; padding:6px 14px; cursor:pointer; user-select:none;" id="remoteWslToggle">
                                <span style="font-size:11px; font-weight:700; color:#a1a1aa; text-transform:uppercase; letter-spacing:0.06em;">WSL</span>
                                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" id="remoteWslCaret" style="transition:transform 0.2s;"><polyline points="6 9 12 15 18 9"/></svg>
                            </div>
                            <div id="remoteWslContent" style="padding:0 14px 8px;">
                                <div style="font-size:12px; color:#71717a; padding:6px 0;">No WSL distros detected.</div>
                            </div>
                        </div>
                        ${wsName ? `<div style="padding:10px 14px; border-top:1px solid rgba(255,255,255,0.06); margin-top:4px;"><div style="font-size:11px; color:#71717a;">Connected: <span style="color:#22c55e;">${wsName}</span></div></div>` : ''}
                    </div>
                `;
                // Toggle sections
                ['Dev', 'Ssh', 'Wsl'].forEach(section => {
                    const toggle = document.getElementById(`remote${section}Toggle`);
                    const content = document.getElementById(`remote${section}Content`);
                    const caret = document.getElementById(`remote${section}Caret`);
                    if (toggle && content && caret) {
                        toggle.addEventListener('click', () => {
                            const isOpen = content.style.display !== 'none';
                            content.style.display = isOpen ? 'none' : 'block';
                            caret.style.transform = isOpen ? 'rotate(-90deg)' : 'rotate(0deg)';
                        });
                    }
                });
            } else if (panel === 'extensions') {
                // Extensions panel — always show INSTALLED section (never fake extensions based on folder state)
                sidebarContent.innerHTML = `
                    <div style="padding:10px 12px;">
                        <!-- Search box -->
                        <div style="position:relative; margin-bottom:10px;">
                            <input type="text" id="extSearchInput" placeholder="Search Extensions in Marketplace" style="width:100%; background:#141416; border:1px solid rgba(255,255,255,0.12); border-radius:4px; padding:6px 10px 6px 30px; color:#fff; font-size:12px; outline:none; box-sizing:border-box;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#71717a" stroke-width="2" style="position:absolute; left:9px; top:50%; transform:translateY(-50%); pointer-events:none;"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                        </div>
                        <!-- Filter dropdown toggle -->
                        <div id="extDropdownToggle" style="display:flex; align-items:center; gap:6px; margin-bottom:8px; cursor:pointer; user-select:none;">
                            <svg id="extDropdownCaret" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#a1a1aa" stroke-width="2" style="transition:transform 0.2s; transform:rotate(0deg);"><polyline points="6 9 12 15 18 9"/></svg>
                            <span style="font-size:11px; font-weight:700; color:#a1a1aa; text-transform:uppercase; letter-spacing:0.06em;">Installed</span>
                        </div>
                        <!-- Installed extensions list -->
                        <div id="extInstalledList" style="display:block;">
                            <div style="font-size:12px; color:#71717a; padding:10px 0; text-align:center;">No extensions installed.</div>
                        </div>
                    </div>
                `;
                // Red focus on search input
                const extSearch = document.getElementById('extSearchInput');
                if (extSearch) {
                    extSearch.addEventListener('focus', () => { extSearch.style.borderColor = '#ef4444'; extSearch.style.boxShadow = '0 0 0 2px rgba(239,68,68,0.25)'; });
                    extSearch.addEventListener('blur', () => { extSearch.style.borderColor = 'rgba(255,255,255,0.12)'; extSearch.style.boxShadow = 'none'; });
                }
                // Toggle installed list
                const toggle = document.getElementById('extDropdownToggle');
                const caret = document.getElementById('extDropdownCaret');
                const list = document.getElementById('extInstalledList');
                if (toggle && list && caret) {
                    toggle.addEventListener('click', () => {
                        const isOpen = list.style.display !== 'none';
                        list.style.display = isOpen ? 'none' : 'block';
                        caret.style.transform = isOpen ? 'rotate(-90deg)' : 'rotate(0deg)';
                    });
                }
        }
    }

    renderFileTree() {
        const sidebarContent = document.getElementById('ideSidebarContent');
        if (!sidebarContent) return;

        const files = Object.keys(this.ideFiles);

        if (files.length === 0) {
            sidebarContent.innerHTML = `
                <div class="ide-sidebar-section">
                    <div class="ide-sidebar-section-header" style="padding:6px 14px; font-size:11px; font-weight:700; color:#71717a; text-transform:uppercase;">NO FOLDER OPENED</div>
                    <p style="color:#6b6b6b; font-size:12px; padding:8px 16px; margin:0;">You have not yet opened a folder.</p>
                    <div style="padding:8px 16px;">
                        <button id="treeOpenFolderBtn" class="ide-sidebar-action-btn" style="width:100%; margin:0; padding:8px 14px; background:transparent; border:1px solid #ef4444; color:#ef4444; border-radius:4px; cursor:pointer; font-size:13px; font-weight:600;">Open Folder</button>
                    </div>
                </div>
            `;
            document.getElementById('treeOpenFolderBtn')?.addEventListener('click', () => this.openUserFolder());
            return;
        }

        // Normal file tree with workspace name
        const wsName = this.currentWorkspaceName || 'WORKSPACE';
        sidebarContent.innerHTML = `
            <div class="ide-sidebar-section">
                <div class="ide-sidebar-section-header" style="display:flex; justify-content:space-between; align-items:center; padding:6px 14px; font-size:11px; font-weight:700; color:#71717a; text-transform:uppercase;">
                    <span>${this.escapeHtml(wsName)}</span>
                    <div style="display:flex; gap:6px;">
                        <button id="treeNewFileBtn" title="New File" style="background:transparent; border:none; color:#a1a1aa; cursor:pointer; font-size:13px;">+</button>
                        <button id="treeUploadBtn" title="Upload File" style="background:transparent; border:none; color:#a1a1aa; cursor:pointer; font-size:12px;">📁</button>
                        <button id="treeCloseFolderBtn" title="Close Folder" style="background:transparent; border:none; color:#a1a1aa; cursor:pointer; font-size:12px;">✕</button>
                    </div>
                </div>
                <div class="ide-file-tree">
                    ${files.sort().map(fileName => {
                        const f = this.ideFiles[fileName];
                        const isActive = this.activeTab === fileName;
                        return `
                            <div class="file-tree-item ${isActive ? 'active' : ''}" data-file="${fileName}">
                                <span class="file-icon ${f ? f.iconClass : ''}">${f ? f.icon : 'F'}</span>
                                <span style="flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${fileName}</span>
                            </div>
                        `;
                    }).join('')}
                </div>
            </div>
        `;

        // Click to open file
        sidebarContent.querySelectorAll('.file-tree-item').forEach(item => {
            item.addEventListener('click', () => {
                const fName = item.dataset.file;
                this.openIdeFile(fName);
            });

            // Right-click for context menu
            item.addEventListener('contextmenu', (e) => {
                e.preventDefault();
                e.stopPropagation();
                const fName = item.dataset.file;
                this.showFileContextMenu(fName, e.clientX, e.clientY);
            });
            
            // Double-click for context menu (as requested by user)
            item.addEventListener('dblclick', (e) => {
                e.preventDefault();
                e.stopPropagation();
                const fName = item.dataset.file;
                this.showFileContextMenu(fName, e.clientX, e.clientY);
            });
        });

        document.getElementById('treeNewFileBtn')?.addEventListener('click', () => this.newTextFile());
        document.getElementById('treeUploadBtn')?.addEventListener('click', () => this.openUserFile());
        document.getElementById('treeCloseFolderBtn')?.addEventListener('click', () => this.closeWorkspaceFolder());
    }

    openIdeFile(fileName) {
        if (!this.ideFiles[fileName]) return;

        if (!this.openTabs.includes(fileName)) {
            this.openTabs.push(fileName);
        }
        this.activeTab = fileName;
        this.saveIdeFilesToStorage();
        this.renderIdeEditor();
        this.renderFileTree();
    }

    closeIdeFile(fileName, e) {
        if (e) e.stopPropagation();

        this.closedTabsHistory.push(fileName);
        this.openTabs = this.openTabs.filter(f => f !== fileName);

        if (this.activeTab === fileName) {
            this.activeTab = this.openTabs.length > 0 ? this.openTabs[this.openTabs.length - 1] : null;
        }

        this.saveIdeFilesToStorage();
        this.renderIdeEditor();
        this.renderFileTree();
    }

    reopenClosedEditor() {
        if (this.closedTabsHistory.length > 0) {
            const last = this.closedTabsHistory.pop();
            this.openIdeFile(last);
            this.showToast(`Reopened ${last}`, 'info');
        }
    }

    newTextFile() {
        let counter = 1;
        let newName = `untitled-${counter}.js`;
        while (this.ideFiles[newName]) {
            counter++;
            newName = `untitled-${counter}.js`;
        }

        this.ideFiles[newName] = {
            path: `src > ${newName}`,
            lang: 'JavaScript',
            icon: 'JS',
            iconClass: 'file-icon-js',
            content: `// ${newName}\nconsole.log("Hello from Antigravity IDE");\n`
        };

        this.saveIdeFilesToStorage();
        this.openIdeFile(newName);
        this.showToast(`Created ${newName}`, 'success');
    }

    openUserFile() {
        const input = document.createElement('input');
        input.type = 'file';
        input.onchange = () => {
            if (input.files.length > 0) {
                const file = input.files[0];
                const reader = new FileReader();
                reader.onload = (e) => {
                    const content = e.target.result;
                    const fName = file.name;
                    const ext = fName.split('.').pop().toLowerCase();
                    let lang = 'Plain Text';
                    let icon = 'TXT';
                    let iconClass = 'file-icon-js';

                    if (['js', 'jsx', 'ts', 'tsx'].includes(ext)) { lang = 'JavaScript'; icon = 'JS'; iconClass = 'file-icon-js'; }
                    else if (['html', 'htm'].includes(ext)) { lang = 'HTML'; icon = 'H'; iconClass = 'file-icon-html'; }
                    else if (['css', 'scss'].includes(ext)) { lang = 'CSS'; icon = 'C'; iconClass = 'file-icon-css'; }
                    else if (ext === 'json') { lang = 'JSON'; icon = '{}'; iconClass = 'file-icon-json'; }
                    else if (ext === 'md') { lang = 'Markdown'; icon = 'M'; iconClass = 'file-icon-md'; }

                    this.ideFiles[fName] = {
                        path: `workspace > ${fName}`,
                        lang,
                        icon,
                        iconClass,
                        content
                    };

                    this.saveIdeFilesToStorage();
                    this.openIdeFile(fName);
                    this.showToast(`Loaded file ${fName}`, 'success');
                };
                reader.readAsText(file);
            }
        };
        input.click();
    }

    openUserFolder() {
        const input = document.createElement('input');
        input.type = 'file';
        input.webkitdirectory = true;
        input.onchange = () => {
            if (input.files.length > 0) {
                // Extract folder name from first file's relative path
                const firstPath = input.files[0].webkitRelativePath;
                const folderName = firstPath ? firstPath.split('/')[0] : 'Workspace';
                this.currentWorkspaceName = folderName;
                localStorage.setItem('jenus-workspace-name', folderName);

                // Clear existing files and load fresh
                this.ideFiles = {};
                this.openTabs = [];
                this.activeTab = null;

                let loadedCount = 0;
                // Binary blacklist — skip actual media/archive/binary formats
                const binaryExts = /\.(png|jpg|jpeg|gif|bmp|webp|ico|svg|mp4|webm|mp3|wav|ogg|pdf|zip|tar|gz|rar|7z|exe|dll|so|bin|wasm|ttf|woff|woff2|eot|otf|class|pyc|o|a|lib|pdb|db|sqlite)$/i;

                // Filter: skip huge files (>2MB) AND actual binaries
                const filesToRead = Array.from(input.files).filter(f =>
                    f.size < 2 * 1024 * 1024 && !f.name.match(binaryExts)
                );

                if (filesToRead.length === 0) {
                    this.showToast(`No readable files found in "${folderName}"`, 'error');
                    return;
                }

                filesToRead.forEach(file => {
                    const reader = new FileReader();
                    reader.onload = (e) => {
                        const meta = this.getFileMeta(file.name);
                        const content = e.target.result;
                        this.ideFiles[file.name] = {
                            path: file.webkitRelativePath.replace(/\//g, ' > '),
                            lang: meta.lang,
                            icon: meta.icon,
                            iconClass: meta.iconClass,
                            content: content
                        };
                        loadedCount++;
                        if (loadedCount === filesToRead.length) {
                            this.saveIdeFilesToStorage();
                            this.renderFileTree();
                            // Open first text/code file
                            const firstFile = Object.keys(this.ideFiles)[0];
                            if (firstFile) this.openIdeFile(firstFile);
                            this.renderIdeEditor();
                        }
                    };
                    reader.readAsText(file);
                });

                this.showToast(`Loaded "${folderName}" — ${filesToRead.length} file(s)`, 'success');
            }
        };
        input.click();
    }

    saveCurrentFile() {
        if (!this.activeTab || !this.ideFiles[this.activeTab]) return;

        const textarea = document.querySelector('.code-editor-textarea');
        if (textarea) {
            this.ideFiles[this.activeTab].content = textarea.value;
        }

        this.unsavedFiles.delete(this.activeTab);
        this.saveIdeFilesToStorage();
        this.renderIdeEditor();
        this.showToast(`Saved ${this.activeTab}`, 'success');
    }

    saveAsCurrentFile() {
        if (!this.activeTab || !this.ideFiles[this.activeTab]) return;
        const current = this.ideFiles[this.activeTab];
        const blob = new Blob([current.content], { type: 'text/plain;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = this.activeTab;
        a.click();
        this.showToast(`Downloaded ${this.activeTab}`, 'success');
    }

    saveAllFiles() {
        this.saveCurrentFile();
        this.unsavedFiles.clear();
        this.showToast('All files saved', 'success');
    }

    /* ==========================================================
       FILE META DETECTION — Extension to Language/Icon mapping
       ========================================================== */
    getFileMeta(fileName) {
        const ext = fileName.split('.').pop().toLowerCase();
        const map = {
            'js': { lang: 'JavaScript', icon: 'JS', iconClass: 'file-icon-js' },
            'jsx': { lang: 'JavaScript (React)', icon: 'JS', iconClass: 'file-icon-js' },
            'ts': { lang: 'TypeScript', icon: 'TS', iconClass: 'file-icon-js' },
            'tsx': { lang: 'TypeScript (React)', icon: 'TS', iconClass: 'file-icon-js' },
            'html': { lang: 'HTML', icon: 'H', iconClass: 'file-icon-html' },
            'htm': { lang: 'HTML', icon: 'H', iconClass: 'file-icon-html' },
            'css': { lang: 'CSS', icon: 'C', iconClass: 'file-icon-css' },
            'scss': { lang: 'SCSS', icon: 'S', iconClass: 'file-icon-css' },
            'less': { lang: 'LESS', icon: 'L', iconClass: 'file-icon-css' },
            'json': { lang: 'JSON', icon: '{}', iconClass: 'file-icon-json' },
            'md': { lang: 'Markdown', icon: 'M', iconClass: 'file-icon-md' },
            'py': { lang: 'Python', icon: 'PY', iconClass: 'file-icon-js' },
            'rb': { lang: 'Ruby', icon: 'RB', iconClass: 'file-icon-js' },
            'go': { lang: 'Go', icon: 'GO', iconClass: 'file-icon-js' },
            'rs': { lang: 'Rust', icon: 'RS', iconClass: 'file-icon-js' },
            'java': { lang: 'Java', icon: 'J', iconClass: 'file-icon-js' },
            'cpp': { lang: 'C++', icon: 'C+', iconClass: 'file-icon-js' },
            'c': { lang: 'C', icon: 'C', iconClass: 'file-icon-js' },
            'sh': { lang: 'Shell', icon: '$', iconClass: 'file-icon-git' },
            'yml': { lang: 'YAML', icon: 'Y', iconClass: 'file-icon-json' },
            'yaml': { lang: 'YAML', icon: 'Y', iconClass: 'file-icon-json' },
            'xml': { lang: 'XML', icon: 'X', iconClass: 'file-icon-html' },
            'svg': { lang: 'SVG', icon: 'S', iconClass: 'file-icon-html' },
            'txt': { lang: 'Plain Text', icon: 'T', iconClass: 'file-icon-md' },
            'gitignore': { lang: 'Git', icon: 'G', iconClass: 'file-icon-git' },
            'env': { lang: 'Environment', icon: '.', iconClass: 'file-icon-git' },
        };
        // Check if entire filename matches (e.g., .gitignore)
        if (fileName.startsWith('.') && map[fileName.slice(1)]) {
            return map[fileName.slice(1)];
        }
        return map[ext] || { lang: 'Plain Text', icon: 'F', iconClass: 'file-icon-md' };
    }

    /* ==========================================================
       FILE CONTEXT MENU (Right-Click) — VS Code Authentic
       ========================================================== */
    showFileContextMenu(fileName, x, y) {
        this.contextMenuTarget = fileName;
        const menu = document.getElementById('vsFileContextMenu');
        if (!menu) return;

        // Position with boundary check
        const menuW = 260, menuH = 380;
        const posX = Math.min(x, window.innerWidth - menuW - 10);
        const posY = Math.min(y, window.innerHeight - menuH - 10);
        menu.style.left = posX + 'px';
        menu.style.top = posY + 'px';
        menu.classList.add('active');
    }

    closeFileContextMenu() {
        const menu = document.getElementById('vsFileContextMenu');
        if (menu) menu.classList.remove('active');
        this.contextMenuTarget = null;
    }

    setupContextMenuListeners() {
        const menu = document.getElementById('vsFileContextMenu');
        if (!menu) return;

        // Click outside to close
        document.addEventListener('click', (e) => {
            if (!menu.contains(e.target)) {
                this.closeFileContextMenu();
            }
        });

        // Escape to close
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') this.closeFileContextMenu();
        });

        // Handle context menu item clicks
        menu.querySelectorAll('.vs-context-item').forEach(item => {
            item.addEventListener('click', (e) => {
                e.stopPropagation();
                const action = item.dataset.action;
                const fileName = this.contextMenuTarget;
                this.closeFileContextMenu();
                if (!fileName) return;

                switch (action) {
                    case 'open-side':
                        this.openIdeFile(fileName);
                        this.showToast(`Opened ${fileName}`, 'info');
                        break;
                    case 'open-with':
                        this.openIdeFile(fileName);
                        this.showToast(`Opened ${fileName} with default editor`, 'info');
                        break;
                    case 'reveal-explorer':
                        this.showToast(`Revealed ${fileName} in Explorer`, 'info');
                        break;
                    case 'open-terminal':
                        // Switch to terminal and show path
                        const tp = document.getElementById('ideTerminalPanel');
                        if (tp) tp.style.display = 'flex';
                        this.showToast(`Terminal opened for ${fileName}`, 'info');
                        break;
                    case 'compare':
                        this.showToast(`Selected ${fileName} for compare`, 'info');
                        break;
                    case 'timeline':
                        this.showToast(`Timeline opened for ${fileName}`, 'info');
                        break;
                    case 'cut':
                        this.showToast(`Cut ${fileName}`, 'info');
                        break;
                    case 'copy':
                        // Copy file content to clipboard
                        if (this.ideFiles[fileName]) {
                            navigator.clipboard.writeText(this.ideFiles[fileName].content).then(() => {
                                this.showToast(`Copied content of ${fileName}`, 'success');
                            });
                        }
                        break;
                    case 'copy-path':
                        navigator.clipboard.writeText(this.ideFiles[fileName]?.path?.replace(/ > /g, '/') || fileName).then(() => {
                            this.showToast(`Path copied: ${fileName}`, 'success');
                        });
                        break;
                    case 'copy-relative-path':
                        navigator.clipboard.writeText(fileName).then(() => {
                            this.showToast(`Relative path copied: ${fileName}`, 'success');
                        });
                        break;
                    case 'rename':
                        this.promptRenameFile(fileName);
                        break;
                    case 'delete':
                        this.promptDeleteFile(fileName);
                        break;
                }
            });
        });
    }

    /* ==========================================================
       FILE OPERATIONS — Delete, Rename, Close Workspace, Load Sample
       ========================================================== */
    promptDeleteFile(fileName) {
        this.deleteIdeFile(fileName);
    }

    deleteIdeFile(fileName) {
        if (!fileName) return;

        // Collect all file keys that match this file or are within this folder (e.g., cov)
        const keysToDelete = Object.keys(this.ideFiles).filter(k => 
            k === fileName || 
            k.startsWith(fileName + '/') || 
            k.startsWith(fileName + '\\') ||
            (this.ideFiles[k] && this.ideFiles[k].path && (
                this.ideFiles[k].path === fileName ||
                this.ideFiles[k].path.startsWith(fileName + ' > ') ||
                this.ideFiles[k].path.includes('/' + fileName + '/') ||
                this.ideFiles[k].path.endsWith(' > ' + fileName)
            ))
        );

        if (keysToDelete.length === 0 && this.ideFiles[fileName]) {
            keysToDelete.push(fileName);
        }

        keysToDelete.forEach(k => {
            delete this.ideFiles[k];
            this.openTabs = this.openTabs.filter(f => f !== k);
            this.unsavedFiles.delete(k);
        });

        // Fix active tab
        if (this.activeTab && !this.ideFiles[this.activeTab]) {
            this.activeTab = this.openTabs.length > 0 ? this.openTabs[this.openTabs.length - 1] : null;
        }

        this.saveIdeFilesToStorage();
        this.renderFileTree();
        this.renderIdeEditor();
        this.showToast(`Deleted ${fileName}`, 'info');
    }

    promptRenameFile(fileName) {
        const newName = prompt(`Rename "${fileName}" to:`, fileName);
        if (!newName || newName === fileName) return;
        if (this.ideFiles[newName]) {
            this.showToast(`File "${newName}" already exists!`, 'error');
            return;
        }

        // Copy data to new name
        const fileData = { ...this.ideFiles[fileName] };
        const meta = this.getFileMeta(newName);
        fileData.lang = meta.lang;
        fileData.icon = meta.icon;
        fileData.iconClass = meta.iconClass;
        fileData.path = fileData.path.replace(fileName, newName);

        this.ideFiles[newName] = fileData;
        delete this.ideFiles[fileName];

        // Update open tabs
        this.openTabs = this.openTabs.map(f => f === fileName ? newName : f);
        if (this.activeTab === fileName) this.activeTab = newName;

        // Update unsaved set
        if (this.unsavedFiles.has(fileName)) {
            this.unsavedFiles.delete(fileName);
            this.unsavedFiles.add(newName);
        }

        this.saveIdeFilesToStorage();
        this.renderFileTree();
        this.renderIdeEditor();
        this.showToast(`Renamed to ${newName}`, 'success');
    }

    closeWorkspaceFolder() {
        if (Object.keys(this.ideFiles).length > 0 && !confirm('Close workspace? Unsaved changes will be lost.')) return;

        this.ideFiles = {};
        this.openTabs = [];
        this.activeTab = null;
        this.currentWorkspaceName = null;
        this.unsavedFiles.clear();

        localStorage.removeItem('jenus-ide-files');
        localStorage.removeItem('jenus-ide-tabs');
        localStorage.removeItem('jenus-ide-active-tab');
        localStorage.removeItem('jenus-workspace-name');

        this.renderFileTree();
        this.renderIdeEditor();
        this.showToast('Workspace closed', 'info');
    }

    loadSampleProject() {
        this.ideFiles = JSON.parse(JSON.stringify(this.sampleFiles));
        this.currentWorkspaceName = 'JENUS 2.0 SAMPLE';
        localStorage.setItem('jenus-workspace-name', this.currentWorkspaceName);
        this.openTabs = [];
        this.activeTab = null;

        this.saveIdeFilesToStorage();
        this.renderFileTree();
        this.openIdeFile('app.js');
        this.showToast('Sample project loaded!', 'success');
    }
    highlightCode(text, ext) {
        if (!text) return '';
        let html = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        if (['js', 'jsx', 'ts', 'tsx'].includes(ext)) {
            html = html
                .replace(/("[^"]*"|'[^']*'|`[^`]*`)/g, '<span style="color:#a6e22e;">$1</span>')
                .replace(/\b(const|let|var|function|return|if|else|for|while|switch|case|break|class|extends|import|export|from|new|this|await|async|try|catch|true|false|null|undefined)\b/g, '<span style="color:#f92672;">$1</span>')
                .replace(/\b(console|window|document|Math|JSON|Object|Array|String|Number|Boolean|Promise)\b/g, '<span style="color:#66d9ef;">$1</span>')
                .replace(/(\/\/.*|\/\*[\s\S]*?\*\/)/g, '<span style="color:#75715e;">$1</span>');
        } else if (['css', 'scss'].includes(ext)) {
            html = html
                .replace(/([a-zA-Z-]+)\s*:/g, '<span style="color:#66d9ef;">$1</span>:')
                .replace(/(:)\s*([^;]+)(;)/g, '$1<span style="color:#a6e22e;"> $2</span>$3')
                .replace(/(\..*?|#.*?|.*?)\s*\{/g, '<span style="color:#f92672;">$1</span> {')
                .replace(/(\/\*[\s\S]*?\*\/)/g, '<span style="color:#75715e;">$1</span>');
        } else if (['html', 'htm'].includes(ext)) {
            html = html
                .replace(/(&lt;[a-zA-Z0-9-]+|&gt;|&lt;\/[a-zA-Z0-9-]+&gt;)/g, '<span style="color:#f92672;">$1</span>')
                .replace(/([a-zA-Z-]+)=/g, '<span style="color:#a6e22e;">$1</span>=')
                .replace(/("[^"]*")/g, '<span style="color:#e6db74;">$1</span>');
        }
        return html;
    }

    renderIdeEditor() {
        const tabsBar = document.getElementById('editorTabsBar');
        const tabsScroll = document.querySelector('.editor-tabs-scroll');
        const breadcrumbs = document.getElementById('editorBreadcrumbs');
        const codeEditorContainer = document.getElementById('codeEditorContainer');
        const heroWatermark = document.getElementById('jenusWorkspaceHero');
        const titlebarFilename = document.querySelector('.titlebar-filename');
        const statusbarLang = document.querySelector('.statusbar-lang');
        const agentContextTitle = document.getElementById('ideAgentContextTitle');

        // If no file is open, show clean Hero Watermark
        if (!this.activeTab || !this.ideFiles[this.activeTab]) {
            if (tabsBar) tabsBar.style.display = 'none';
            if (breadcrumbs) breadcrumbs.style.display = 'none';
            if (codeEditorContainer) codeEditorContainer.style.display = 'none';
            if (heroWatermark) heroWatermark.style.display = 'flex';
            if (titlebarFilename) titlebarFilename.textContent = 'JENUS';
            if (statusbarLang) statusbarLang.textContent = 'Plain Text';
            if (agentContextTitle) agentContextTitle.textContent = 'JENUS';
            return;
        }

        // Active file is open
        const currentFile = this.ideFiles[this.activeTab];

        if (tabsBar) tabsBar.style.display = 'flex';
        if (breadcrumbs) breadcrumbs.style.display = 'flex';
        if (codeEditorContainer) codeEditorContainer.style.display = 'flex';
        if (heroWatermark) heroWatermark.style.display = 'none';

        if (titlebarFilename) titlebarFilename.textContent = `${this.activeTab} — JENUS`;
        if (statusbarLang) statusbarLang.textContent = currentFile.lang;
        if (agentContextTitle) agentContextTitle.textContent = `${this.activeTab} (JENUS active)`;

        // Render Tabs
        if (tabsScroll) {
            tabsScroll.innerHTML = this.openTabs.map(fileName => {
                const f = this.ideFiles[fileName];
                const isActive = fileName === this.activeTab;
                const isUnsaved = this.unsavedFiles.has(fileName);
                return `
                    <div class="editor-tab ${isActive ? 'active' : ''}" data-file="${fileName}">
                        <span class="file-icon ${f ? f.iconClass : ''}">${f ? f.icon : 'F'}</span>
                        <span class="tab-label">${fileName}</span>
                        ${isUnsaved ? '<span class="tab-unsaved-dot"></span>' : ''}
                        <button class="tab-close" data-file="${fileName}" title="Close (Ctrl+W)">×</button>
                    </div>
                `;
            }).join('');

            tabsScroll.querySelectorAll('.editor-tab').forEach(tab => {
                tab.addEventListener('click', (e) => {
                    if (e.target.closest('.tab-close')) {
                        const fileToClose = e.target.closest('.tab-close').dataset.file;
                        this.closeIdeFile(fileToClose, e);
                        return;
                    }
                    this.openIdeFile(tab.dataset.file);
                });
            });
        }

        // Render Breadcrumbs
        if (breadcrumbs) {
            const parts = currentFile.path.split(' > ');
            breadcrumbs.innerHTML = parts.map((p, i) => `
                <span class="breadcrumb-item ${i === parts.length - 1 ? 'active' : ''}">${p}</span>
                ${i < parts.length - 1 ? '<span class="breadcrumb-sep">›</span>' : ''}
            `).join('');
        }

        // Render Code Editor with Line Numbers & Real-time Editable Textarea
        const codeEditor = document.getElementById('codeEditor');
        if (codeEditor) {
            const lines = currentFile.content.split('\n');
            const lineCount = lines.length;

            const ext = this.activeTab.split('.').pop().toLowerCase();
            codeEditor.innerHTML = `
                <div class="editor-editor-inner" style="position:relative;">
                    <!-- Line Numbers Gutter -->
                    <div class="editor-gutter" id="editorGutter">
                        ${Array.from({ length: lineCount }, (_, i) => `<div>${i + 1}</div>`).join('')}
                    </div>
                    <!-- Live Editable Code Area -->
                    <div style="position:relative; flex:1; width:calc(100% - 50px); height:100%; overflow:hidden;">
                        <!-- Highlighted Code Background -->
                        <pre id="highlightedCode" style="position:absolute; top:0; left:0; width:100%; height:100%; margin:0; padding:16px; font-family:'Consolas', 'Fira Code', 'Monaco', monospace; font-size:${this.settings.fontSize || 13}px; line-height:20px; color:#e5e5e5; white-space:${this.settings.wordWrap ? 'pre-wrap' : 'pre'}; word-break:normal; pointer-events:none; overflow:hidden;">${this.highlightCode(currentFile.content, ext)}</pre>
                        
                        <!-- Editable Textarea -->
                        <textarea class="code-editor-textarea" spellcheck="false" style="position:absolute; top:0; left:0; font-size:${this.settings.fontSize || 13}px; white-space:${this.settings.wordWrap ? 'pre-wrap' : 'pre'}; color:transparent; caret-color:white; background:transparent;">${this.escapeHtml(currentFile.content)}</textarea>
                    </div>
                </div>
            `;

            const textarea = codeEditor.querySelector('.code-editor-textarea');
            const gutter = codeEditor.querySelector('#editorGutter');
            const highlightedCode = codeEditor.querySelector('#highlightedCode');

            if (textarea) {
                textarea.addEventListener('scroll', () => {
                    if (gutter) gutter.scrollTop = textarea.scrollTop;
                    if (highlightedCode) {
                        highlightedCode.scrollTop = textarea.scrollTop;
                        highlightedCode.scrollLeft = textarea.scrollLeft;
                    }
                });

                textarea.addEventListener('input', () => {
                    const newContent = textarea.value;
                    currentFile.content = newContent;
                    this.unsavedFiles.add(this.activeTab);
                    
                    if (highlightedCode) {
                        highlightedCode.innerHTML = this.highlightCode(newContent, ext);
                    }

                    // Update line count gutter
                    const count = newContent.split('\n').length;
                    if (gutter) {
                        gutter.innerHTML = Array.from({ length: count }, (_, i) => `<div>${i + 1}</div>`).join('');
                    }

                    // Show unsaved indicator on tab
                    const activeTabEl = tabsScroll?.querySelector(`.editor-tab[data-file="${this.activeTab}"]`);
                    if (activeTabEl && !activeTabEl.querySelector('.tab-unsaved-dot')) {
                        const dot = document.createElement('span');
                        dot.className = 'tab-unsaved-dot';
                        activeTabEl.insertBefore(dot, activeTabEl.querySelector('.tab-close'));
                    }

                    if (this.settings.autoSave) {
                        this.saveIdeFilesToStorage();
                    }
                });

                // Tab key support in textarea
                textarea.addEventListener('keydown', (e) => {
                    if (e.key === 'Tab') {
                        e.preventDefault();
                        const start = textarea.selectionStart;
                        const end = textarea.selectionEnd;
                        textarea.value = textarea.value.substring(0, start) + "    " + textarea.value.substring(end);
                        textarea.selectionStart = textarea.selectionEnd = start + 4;
                    }
                });
            }
        }
    }

    setupFindBar() {
        const findInput = document.getElementById('editorFindInput');
        const replaceInput = document.getElementById('editorReplaceInput');
        const findNextBtn = document.getElementById('editorFindNextBtn');
        const findCloseBtn = document.getElementById('editorFindCloseBtn');
        const replaceBtn = document.getElementById('editorReplaceBtn');
        const replaceAllBtn = document.getElementById('editorReplaceAllBtn');
        const findBar = document.getElementById('editorFindBar');

        if (findCloseBtn && findBar) {
            findCloseBtn.addEventListener('click', () => findBar.style.display = 'none');
        }

        if (findNextBtn && findInput) {
            findNextBtn.addEventListener('click', () => {
                const q = findInput.value;
                const textarea = document.querySelector('.code-editor-textarea');
                if (textarea && q) {
                    const idx = textarea.value.indexOf(q, textarea.selectionEnd);
                    if (idx !== -1) {
                        textarea.focus();
                        textarea.setSelectionRange(idx, idx + q.length);
                    } else {
                        const wrapIdx = textarea.value.indexOf(q);
                        if (wrapIdx !== -1) {
                            textarea.focus();
                            textarea.setSelectionRange(wrapIdx, wrapIdx + q.length);
                        } else {
                            this.showToast('No matches found', 'info');
                        }
                    }
                }
            });
        }

        if (replaceBtn && findInput && replaceInput) {
            replaceBtn.addEventListener('click', () => {
                const textarea = document.querySelector('.code-editor-textarea');
                const findVal = findInput.value;
                const repVal = replaceInput.value;
                if (textarea && findVal) {
                    if (textarea.value.includes(findVal)) {
                        textarea.value = textarea.value.replace(findVal, repVal);
                        this.saveCurrentFile();
                        this.showToast('Replaced 1 occurrence', 'success');
                    }
                }
            });
        }

        if (replaceAllBtn && findInput && replaceInput) {
            replaceAllBtn.addEventListener('click', () => {
                const textarea = document.querySelector('.code-editor-textarea');
                const findVal = findInput.value;
                const repVal = replaceInput.value;
                if (textarea && findVal) {
                    const parts = textarea.value.split(findVal);
                    if (parts.length > 1) {
                        textarea.value = parts.join(repVal);
                        this.saveCurrentFile();
                        this.showToast(`Replaced ${parts.length - 1} occurrences`, 'success');
                    }
                }
            });
        }
    }

    /* ==========================================================
       COMMAND PALETTE (Ctrl+P / Ctrl+Shift+P)
       ========================================================== */
    setupCommandPalette() {
        const input = document.getElementById('commandPaletteInput');
        const backdrop = document.getElementById('commandPaletteBackdrop');

        if (backdrop) {
            backdrop.addEventListener('click', (e) => {
                if (e.target === backdrop) this.closeCommandPalette();
            });
        }

        if (input) {
            input.addEventListener('input', () => {
                const query = input.value.toLowerCase().trim();
                this.renderCommandPaletteResults(query);
            });
        }
    }

    openCommandPalette(mode = 'all') {
        const backdrop = document.getElementById('commandPaletteBackdrop');
        const input = document.getElementById('commandPaletteInput');
        if (!backdrop || !input) return;

        backdrop.classList.add('active');
        input.value = '';
        input.placeholder = mode === 'file' ? 'Type file name to open...' : 'Type a command or file name...';
        input.focus();
        this.renderCommandPaletteResults('', mode);
    }

    closeCommandPalette() {
        const backdrop = document.getElementById('commandPaletteBackdrop');
        if (backdrop) backdrop.classList.remove('active');
    }

    renderCommandPaletteResults(query = '', mode = 'all') {
        const list = document.getElementById('commandPaletteList');
        if (!list) return;

        const commands = [
            { name: 'File: New Text File', shortcut: 'Ctrl+N', action: () => this.newTextFile() },
            { name: 'File: Open File...', shortcut: 'Ctrl+O', action: () => this.openUserFile() },
            { name: 'File: Save', shortcut: 'Ctrl+S', action: () => this.saveCurrentFile() },
            { name: 'View: Toggle Primary Side Bar', shortcut: 'Ctrl+B', action: () => this.executeMenuCommand('Primary Side Bar') },
            { name: 'View: Toggle Terminal', shortcut: 'Ctrl+`', action: () => this.executeMenuCommand('Terminal') },
            { name: 'View: Toggle Full Screen', shortcut: 'F11', action: () => this.executeMenuCommand('Full Screen') },
            { name: 'Preferences: Open Settings', shortcut: 'Ctrl+,', action: () => this.openModal('settings') },
            { name: 'Preferences: MCP Plugins', shortcut: '', action: () => this.openModal('mcp') },
            { name: 'Help: About JENUS 2.0', shortcut: '', action: () => this.openModal('about') }
        ];

        let results = [];

        // Files
        Object.keys(this.ideFiles).forEach(f => {
            if (!query || f.toLowerCase().includes(query)) {
                results.push({
                    name: `Open: ${f}`,
                    shortcut: 'File',
                    action: () => this.openIdeFile(f)
                });
            }
        });

        // Commands
        if (mode !== 'file') {
            commands.forEach(cmd => {
                if (!query || cmd.name.toLowerCase().includes(query)) {
                    results.push(cmd);
                }
            });
        }

        if (results.length === 0) {
            list.innerHTML = '<div style="padding:12px 16px; font-size:12px; color:#71717a;">No matching commands or files</div>';
            return;
        }

        list.innerHTML = results.map((r, i) => `
            <div class="command-palette-item ${i === 0 ? 'active' : ''}" data-index="${i}">
                <span>${this.escapeHtml(r.name)}</span>
                ${r.shortcut ? `<span class="item-shortcut">${r.shortcut}</span>` : ''}
            </div>
        `).join('');

        list.querySelectorAll('.command-palette-item').forEach((item, idx) => {
            item.addEventListener('click', () => {
                this.closeCommandPalette();
                if (results[idx] && results[idx].action) {
                    results[idx].action();
                }
            });
        });
    }

    /* ==========================================================
       INTERACTIVE TERMINAL (BASH / NODE / FS COMMANDS)
       ========================================================== */
    setupTerminal() {
        const terminalInput = document.getElementById('terminalInput');
        const terminalCloseBtn = document.getElementById('terminalCloseBtn');
        const terminalClearBtn = document.getElementById('terminalClearBtn');
        const terminalNewBtn = document.getElementById('terminalNewBtn');
        const ideTerminalPanel = document.getElementById('ideTerminalPanel');

        // Tab switching
        document.querySelectorAll('#ideTerminalTabs .terminal-tab-item').forEach(tab => {
            tab.addEventListener('click', () => {
                const target = tab.dataset.tab;
                this.switchTerminalTab(target);
            });
        });

        if (terminalCloseBtn && ideTerminalPanel) {
            terminalCloseBtn.addEventListener('click', () => ideTerminalPanel.style.display = 'none');
        }

        if (terminalClearBtn) {
            terminalClearBtn.addEventListener('click', () => {
                const hist = document.getElementById('terminalHistory');
                if (hist) hist.innerHTML = '';
            });
        }

        if (terminalNewBtn) {
            terminalNewBtn.addEventListener('click', () => {
                this.switchTerminalTab('terminal');
                const hist = document.getElementById('terminalHistory');
                if (hist) {
                    hist.innerHTML += `<div style="color:#ef4444; margin:8px 0 4px 0;">[New Terminal Session - pid:${Math.floor(Math.random()*9000+1000)}]</div>`;
                }
                terminalInput?.focus();
            });
        }

        if (terminalInput) {
            terminalInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    const cmd = terminalInput.value.trim();
                    terminalInput.value = '';
                    if (cmd) {
                        this.terminalCommandHistory.push(cmd);
                        this.terminalHistoryIndex = this.terminalCommandHistory.length;
                        this.executeTerminalCommand(cmd);
                    }
                } else if (e.key === 'ArrowUp') {
                    if (this.terminalHistoryIndex > 0) {
                        this.terminalHistoryIndex--;
                        terminalInput.value = this.terminalCommandHistory[this.terminalHistoryIndex] || '';
                    }
                } else if (e.key === 'ArrowDown') {
                    if (this.terminalHistoryIndex < this.terminalCommandHistory.length - 1) {
                        this.terminalHistoryIndex++;
                        terminalInput.value = this.terminalCommandHistory[this.terminalHistoryIndex] || '';
                    } else {
                        this.terminalHistoryIndex = this.terminalCommandHistory.length;
                        terminalInput.value = '';
                    }
                }
            });
        }
    }

    switchTerminalTab(targetTab) {
        document.querySelectorAll('#ideTerminalTabs .terminal-tab-item').forEach(t => {
            t.classList.toggle('active', t.dataset.tab === targetTab);
            t.style.background = (t.dataset.tab === targetTab) ? 'rgba(255,255,255,0.06)' : 'transparent';
            t.style.color = (t.dataset.tab === targetTab) ? '#f4f4f5' : '#71717a';
        });

        document.querySelectorAll('.terminal-panel-content').forEach(c => c.style.display = 'none');
        const activeContent = document.getElementById(`${targetTab}TabContent`);
        if (activeContent) activeContent.style.display = 'block';
    }

    executeTerminalCommand(cmdText) {
        const hist = document.getElementById('terminalHistory');
        if (!hist) return;

        // Print command echo
        const cmdLine = document.createElement('div');
        cmdLine.innerHTML = `<span style="color:#22c55e; font-weight:600;">jenus@antigravity:~$</span> <span>${this.escapeHtml(cmdText)}</span>`;
        hist.appendChild(cmdLine);

        const tokens = cmdText.trim().split(/\s+/);
        const command = tokens[0].toLowerCase();
        const arg = tokens[1] || '';

        let outputHtml = '';

        switch (command) {
            case 'help':
                outputHtml = `
                    <div style="color:#38bdf8; font-size:12px; line-height:1.6;">
                        Available Commands:<br>
                        - <b style="color:#fff;">help</b>: Display this assistance menu<br>
                        - <b style="color:#fff;">ls</b>: List files in workspace<br>
                        - <b style="color:#fff;">cat &lt;file&gt;</b>: Print file content<br>
                        - <b style="color:#fff;">node &lt;file&gt;</b> or <b style="color:#fff;">run</b>: Run JS file in sandbox<br>
                        - <b style="color:#fff;">echo &lt;text&gt;</b>: Print message to stdout<br>
                        - <b style="color:#fff;">git status</b>: Inspect repository state<br>
                        - <b style="color:#fff;">clear</b>: Clear terminal screen<br>
                        - <b style="color:#fff;">whoami</b> / <b style="color:#fff;">version</b> / <b style="color:#fff;">date</b>
                    </div>
                `;
                break;

            case 'ls':
                const files = Object.keys(this.ideFiles);
                outputHtml = `<div style="color:#4ade80; display:flex; flex-wrap:wrap; gap:12px; font-size:12.5px;">${files.map(f => `<span>${f}</span>`).join('')}</div>`;
                break;

            case 'cat':
                if (!arg) {
                    outputHtml = `<div style="color:#ef4444;">Usage: cat &lt;filename&gt;</div>`;
                } else if (this.ideFiles[arg]) {
                    outputHtml = `<pre style="color:#e2e8f0; font-family:monospace; margin:4px 0; font-size:12px;">${this.escapeHtml(this.ideFiles[arg].content)}</pre>`;
                } else {
                    outputHtml = `<div style="color:#ef4444;">cat: ${arg}: No such file or directory</div>`;
                }
                break;

            case 'clear':
                hist.innerHTML = '';
                return;

            case 'node':
            case 'run':
                const targetFile = arg || this.activeTab || 'app.js';
                if (this.ideFiles[targetFile]) {
                    outputHtml = `<div style="color:#eab308;">[Node.js v20.12.0] Executing ${targetFile}...</div>`;
                    try {
                        let captured = '';
                        const fakeConsole = {
                            log: (...args) => { captured += args.join(' ') + '\n'; },
                            error: (...args) => { captured += 'ERROR: ' + args.join(' ') + '\n'; }
                        };
                        const runFn = new Function('console', this.ideFiles[targetFile].content);
                        runFn(fakeConsole);
                        outputHtml += `<div style="color:#22c55e; white-space:pre;">${this.escapeHtml(captured || 'Script executed with code 0 (no output)')}</div>`;
                    } catch (err) {
                        outputHtml += `<div style="color:#ef4444;">Runtime Error: ${this.escapeHtml(err.message)}</div>`;
                    }
                } else {
                    outputHtml = `<div style="color:#ef4444;">node: Cannot find module '${targetFile}'</div>`;
                }
                break;

            case 'echo':
                outputHtml = `<div>${this.escapeHtml(tokens.slice(1).join(' '))}</div>`;
                break;

            case 'date':
                outputHtml = `<div>${new Date().toUTCString()}</div>`;
                break;

            case 'whoami':
                outputHtml = `<div style="color:#38bdf8;">jenus-engineer (Antigravity Root)</div>`;
                break;

            case 'version':
                outputHtml = `<div>JENUS IDE Antigravity v2.0.0-PRO</div>`;
                break;

            case 'git':
                if (arg === 'status') {
                    outputHtml = `
                        <div style="font-size:12px; color:#cbd5e1;">
                            On branch main<br>
                            Your branch is up to date with 'origin/main'.<br>
                            <span style="color:#22c55e;">Changes to be committed:</span><br>
                            &nbsp;&nbsp;modified: app.js<br>
                            &nbsp;&nbsp;modified: styles.css
                        </div>
                    `;
                } else {
                    outputHtml = `<div>git: command recognized. Status: operational.</div>`;
                }
                break;

            default:
                outputHtml = `<div style="color:#ef4444;">bash: ${this.escapeHtml(command)}: command not found. Type 'help' for options.</div>`;
                break;
        }

        const resDiv = document.createElement('div');
        resDiv.innerHTML = outputHtml;
        hist.appendChild(resDiv);

        // Auto scroll terminal to bottom
        const body = hist.closest('.terminal-body');
        if (body) body.scrollTop = body.scrollHeight;
    }

    /* ==========================================================
       PHASE 7: OVERLAY VIEWS (IMAGES, LIBRARY, PROJECTS)
       ========================================================== */
    setupImagesView() {
        const textarea = document.querySelector('.images-textarea');
        const sendBtn = document.querySelector('.images-input-area .send-btn');
        const closeBtn = document.querySelector('#imagesView .view-close-btn');

        if (closeBtn) closeBtn.addEventListener('click', () => this.showChatView());

        const generate = () => {
            if (!textarea) return;
            const prompt = textarea.value.trim();
            if (!prompt) return;
            textarea.value = '';

            const gradients = ['gradient-1', 'gradient-2', 'gradient-3', 'gradient-4', 'gradient-5'];
            const randGrad = gradients[Math.floor(Math.random() * gradients.length)];

            this.imagesGallery.unshift({
                id: Date.now(),
                prompt,
                gradient: randGrad,
                date: new Date().toISOString().split('T')[0]
            });

            localStorage.setItem('jenus-images', JSON.stringify(this.imagesGallery));
            this.renderImagesGallery();
            this.showToast('Image generated & added to gallery', 'success');
        };

        if (sendBtn) sendBtn.addEventListener('click', generate);
        const imagesVoiceBtn = document.querySelector('#imagesView .voice-btn');
        if (imagesVoiceBtn && textarea) {
            imagesVoiceBtn.addEventListener('click', (e) => {
                this.toggleVoiceInput(textarea, e.currentTarget);
            });
        }
        if (textarea) {
            textarea.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    generate();
                }
            });
        }

        // Preset cards
        document.querySelectorAll('.images-section .image-card').forEach(card => {
            card.addEventListener('click', () => {
                const spanText = card.querySelector('span')?.textContent;
                if (spanText && textarea) {
                    textarea.value = spanText;
                    textarea.focus();
                }
            });
        });
    }

    renderImagesGallery() {
        const gallery = document.querySelector('.images-section .images-gallery');
        if (!gallery) return;

        gallery.innerHTML = this.imagesGallery.map(item => `
            <div class="image-card ${item.gradient}" style="position:relative; overflow:hidden;" data-id="${item.id}">
                <span style="z-index:2; text-shadow:0 2px 4px rgba(0,0,0,0.8);">${this.escapeHtml(item.prompt)}</span>
                <div style="position:absolute; bottom:8px; right:8px; display:flex; gap:6px; z-index:5;">
                    <button class="img-action-btn" title="Download" onclick="event.stopPropagation(); window.jenusApp.showToast('Image downloaded', 'success');" style="background:rgba(0,0,0,0.6); border:none; color:#fff; padding:4px 8px; border-radius:4px; font-size:11px; cursor:pointer;">↓</button>
                    <button class="img-action-btn" title="Delete" onclick="event.stopPropagation(); window.jenusApp.deleteImage(${item.id});" style="background:rgba(239,68,68,0.7); border:none; color:#fff; padding:4px 8px; border-radius:4px; font-size:11px; cursor:pointer;">✕</button>
                </div>
            </div>
        `).join('');
    }

    deleteImage(id) {
        this.imagesGallery = this.imagesGallery.filter(img => img.id !== id);
        localStorage.setItem('jenus-images', JSON.stringify(this.imagesGallery));
        this.renderImagesGallery();
        this.showToast('Image deleted from gallery', 'info');
    }

    setupLibrary() {
        const closeBtn = document.querySelector('#libraryView .view-close-btn');
        if (closeBtn) closeBtn.addEventListener('click', () => this.showChatView());

        const search = document.getElementById('librarySearch');
        if (search) search.addEventListener('input', () => this.renderLibrary());

        const newBtn = document.getElementById('libraryNewBtn');
        if (newBtn) {
            newBtn.addEventListener('click', () => {
                const name = prompt('Asset name:', `New Design Specification ${this.libraryItems.length + 1}.docx`);
                if (name && name.trim()) {
                    this.libraryItems.unshift({
                        id: Date.now(),
                        name: name.trim(),
                        type: name.endsWith('.png') || name.endsWith('.jpg') ? 'images' : 'documents',
                        size: '120 KB',
                        date: new Date().toISOString().split('T')[0]
                    });
                    localStorage.setItem('jenus-library', JSON.stringify(this.libraryItems));
                    this.renderLibrary();
                    this.showToast('Asset added to library', 'success');
                }
            });
        }

        // Tab filters
        document.querySelectorAll('.library-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.library-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                this.currentLibraryTab = tab.dataset.tab;
                this.renderLibrary();
            });
        });
    }

    renderLibrary() {
        const grid = document.getElementById('libraryGrid');
        const empty = document.getElementById('libraryEmpty');
        const search = document.getElementById('librarySearch');
        const query = (search?.value || '').toLowerCase().trim();
        const activeTab = document.querySelector('.library-tab.active')?.dataset.tab || 'all';

        if (!grid) return;

        const filtered = this.libraryItems.filter(item => {
            const matchesTab = activeTab === 'all' || item.type === activeTab;
            const matchesSearch = item.name.toLowerCase().includes(query);
            return matchesTab && matchesSearch;
        });

        if (filtered.length === 0) {
            grid.innerHTML = '';
            if (empty) empty.style.display = 'flex';
        } else {
            if (empty) empty.style.display = 'none';
            grid.innerHTML = filtered.map(item => `
                <div class="library-card" data-id="${item.id}" style="position:relative;">
                    <div class="library-card-preview">
                        ${item.type === 'images'
                            ? '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>'
                            : '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>'
                        }
                    </div>
                    <div class="library-card-info" style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div class="library-card-name">${this.escapeHtml(item.name)}</div>
                            <div class="library-card-meta">${item.size} • ${item.date}</div>
                        </div>
                        <button onclick="window.jenusApp.deleteLibraryItem(${item.id});" title="Delete" style="background:transparent; border:none; color:#71717a; cursor:pointer; font-size:14px; padding:4px;">✕</button>
                    </div>
                </div>
            `).join('');
        }
    }

    deleteLibraryItem(id) {
        this.libraryItems = this.libraryItems.filter(i => i.id !== id);
        localStorage.setItem('jenus-library', JSON.stringify(this.libraryItems));
        this.renderLibrary();
        this.showToast('Asset removed from library', 'info');
    }

    setupProjectsView() {
        const closeBtn = document.querySelector('#projectsView .view-close-btn');
        if (closeBtn) closeBtn.addEventListener('click', () => this.showChatView());

        const search = document.querySelector('#projectsView .projects-search-input');
        if (search) {
            search.addEventListener('input', (e) => {
                const q = e.target.value.toLowerCase().trim();
                this.renderProjectsList(q);
            });
        }
    }

    renderProjectsList(query = '') {
        const list = document.querySelector('#projectsView .projects-list');
        if (!list) return;

        let filtered = this.projects;
        if (query) {
            filtered = filtered.filter(p => p.name.toLowerCase().includes(query) || p.desc.toLowerCase().includes(query));
        }

        list.innerHTML = filtered.map(p => `
            <div class="project-item" data-id="${p.id}" style="cursor:pointer;">
                <div class="project-info">
                    <div class="project-name" style="font-weight:600; color:#f4f4f5; display:flex; align-items:center; gap:6px;">
                        ${p.pinned ? '📌' : ''} ${this.escapeHtml(p.name)}
                    </div>
                    <div style="font-size:12px; color:#71717a; margin-top:4px;">${this.escapeHtml(p.desc)} • ${p.chatsCount} chats</div>
                </div>
                <div class="project-actions" style="display:flex; align-items:center; gap:8px;">
                    <button class="project-menu-btn" onclick="event.stopPropagation(); window.jenusApp.handleProjectMenu(${p.id});" style="background:transparent; border:none; color:#71717a; cursor:pointer; padding:6px; border-radius:4px;">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <circle cx="5" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/>
                        </svg>
                    </button>
                </div>
            </div>
        `).join('');

        list.querySelectorAll('.project-item').forEach(item => {
            item.addEventListener('click', () => {
                const id = parseInt(item.dataset.id);
                const proj = this.projects.find(p => p.id === id);
                if (proj) {
                    this.showChatView();
                    this.showToast(`Opened project: ${proj.name}`, 'info');
                }
            });
        });
    }

    handleProjectMenu(projId) {
        const proj = this.projects.find(p => p.id === projId);
        if (!proj) return;

        const action = prompt(`Project "${proj.name}":\nType: 'rename', 'pin', or 'delete':`);
        if (!action) return;

        if (action.toLowerCase() === 'rename') {
            const newName = prompt('New project name:', proj.name);
            if (newName && newName.trim()) {
                proj.name = newName.trim();
                localStorage.setItem('jenus-projects', JSON.stringify(this.projects));
                this.renderProjectsList();
                this.showToast('Project renamed', 'success');
            }
        } else if (action.toLowerCase() === 'pin') {
            proj.pinned = !proj.pinned;
            localStorage.setItem('jenus-projects', JSON.stringify(this.projects));
            this.renderProjectsList();
            this.showToast(proj.pinned ? 'Project pinned' : 'Project unpinned', 'info');
        } else if (action.toLowerCase() === 'delete') {
            if (confirm(`Delete project "${proj.name}"?`)) {
                this.projects = this.projects.filter(p => p.id !== projId);
                localStorage.setItem('jenus-projects', JSON.stringify(this.projects));
                this.renderProjectsList();
                this.showToast('Project deleted', 'info');
            }
        }
    }
}

// Instantiate JENUS
document.addEventListener('DOMContentLoaded', () => {
    window.jenusApp = new JENUS();
});
