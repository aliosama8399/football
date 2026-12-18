// ==========================================================================
// Football RAG HUD Dashboard JavaScript Client
// ==========================================================================

const API_BASE = '/api/v1';
const GRAPHQL_URL = '/graphql';

// State variables
let token = localStorage.getItem('access_token') || null;
let currentTab = 'predictions-tab';
let selectedLeague = 'Premier_League';
let conversations = [];
let activeConversationId = null;
let mlopsPollTimer = null;
let currentSchedulerEnabled = true;

// On startup
async function refreshSystemStatusHud() {
    const statusEl = document.getElementById('connection-status');
    if (!statusEl) return;
    try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) return;
        const data = await res.json();
        const kg = String(data.kg_provider || 'postgres').toUpperCase();
        const vec = String(data.vector_provider || 'faiss').toUpperCase();
        const lf = data.langfuse_connected ? 'CLOUD LIVE' : 'OFFLINE';
        statusEl.textContent = `KG: ${kg} | VECTOR: ${vec} | LANGFUSE: ${lf}`;
        if (data.langfuse_status) {
            statusEl.title = `Langfuse: ${data.langfuse_status}`;
        }
    } catch (e) {
        console.debug('HUD status refresh skipped:', e);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    try { initTabNavigation(); } catch(e) { console.error('initTabNavigation failed:', e); }
    try { checkAuthStatus(); } catch(e) { console.error('checkAuthStatus failed:', e); }
    try { loadLeagueTeams(selectedLeague); } catch(e) { console.error('loadLeagueTeams failed:', e); }
    try { refreshSystemStatusHud(); } catch(e) { console.error('refreshSystemStatusHud failed:', e); }
    try { setupEventListeners(); } catch(e) { console.error('setupEventListeners failed:', e); }
    console.log('DOMContentLoaded: all init functions attempted');
});

// Navigation handlers
function initTabNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            navItems.forEach(n => n.classList.remove('active'));
            item.classList.add('active');
            
            const targetTab = item.getAttribute('data-tab');
            document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
            document.getElementById(targetTab).classList.add('active');
            
            currentTab = targetTab;
            if (currentTab === 'chat-tab') {
                loadConversations();
            }
            if (currentTab === 'contribute-tab') {
                const contributeLeague = document.getElementById('match-league-select').value;
                loadContributeTeams(contributeLeague);
            }
            if (currentTab === 'best11-tab') {
                const best11League = document.getElementById('best11-league-select').value;
                const best11Season = document.getElementById('best11-season-select')?.value || null;
                loadBest11Teams(best11League, best11Season);
            }
            if (currentTab === 'scout-tab') {
                // Nothing to preload — the scout tab only needs user criteria.
            }
            if (currentTab === 'vision-tab') {
                resumeLatestVisionJobIfAny();
            }
            if (currentTab === 'simulator-tab') {
                const simLeague = document.getElementById('sim-league-select').value;
                loadSimulatorTeams(simLeague);
            }
            if (currentTab === 'saas-tab') {
                loadSaasWorkspace();
            }
            if (currentTab === 'supervisor-tab') {
                fetchSupervisorQueue();
                initMlopsControlPanel();
            } else if (mlopsPollTimer) {
                clearInterval(mlopsPollTimer);
                mlopsPollTimer = null;
            }
        });
    });
}

// Authentication & Token management
async function checkAuthStatus() {
    const userDisplay = document.getElementById('user-display');
    const authBtn = document.getElementById('auth-btn');
    const supervisorEls = document.querySelectorAll('.supervisor-only');
    
    const hideSupervisorElements = () => {
        supervisorEls.forEach(el => { el.style.display = 'none'; });
    };
    const showSupervisorElements = () => {
        supervisorEls.forEach(el => { el.style.display = ''; });
    };
    
    if (token) {
        try {
            const res = await fetch(`${API_BASE}/auth/me`, {
                headers: { 'Authorization': `Bearer ${token}` }
            });
            if (res.ok) {
                const user = await res.json();
                userDisplay.textContent = `USER: ${user.username.toUpperCase()} (${user.role.toUpperCase()})`;
                userDisplay.classList.add('user-display-link');
                authBtn.textContent = 'LOGOUT';
                authBtn.classList.remove('accent-border');
                authBtn.classList.add('muted-btn');
                updateAuthModalTabs(true);
                if (user.role === 'supervisor') {
                    showSupervisorElements();
                } else {
                    hideSupervisorElements();
                }
                const tierBadge = document.getElementById('hud-tier-badge');
                if (tierBadge) {
                    try {
                        const usageRes = await fetch(`${API_BASE}/auth/usage`, {
                            headers: { 'Authorization': `Bearer ${token}` }
                        });
                        if (usageRes.ok) {
                            const usage = await usageRes.json();
                            tierBadge.textContent = String(usage.tier || 'pro').replace(/_/g, ' ').toUpperCase();
                            tierBadge.style.display = '';
                        }
                    } catch (_) { /* optional badge */ }
                }
                return;
            }
        } catch (e) {
            console.error("Auth check failed", e);
        }
    }
    
    // Default to unauthenticated layout
    localStorage.removeItem('access_token');
    token = null;
    userDisplay.textContent = 'UNAUTHENTICATED';
    const tierBadge = document.getElementById('hud-tier-badge');
    if (tierBadge) tierBadge.style.display = 'none';
    userDisplay.classList.remove('user-display-link');
    authBtn.textContent = 'LOGIN / REGISTER';
    authBtn.classList.remove('muted-btn');
    authBtn.classList.add('accent-border');
    updateAuthModalTabs(false);
    hideSupervisorElements();
}

function updateAuthModalTabs(isAuthenticated) {
    const tabLogin = document.getElementById('tab-login');
    const tabRegister = document.getElementById('tab-register');
    const tabChangePassword = document.getElementById('tab-change-password');

    tabLogin.style.display = isAuthenticated ? 'none' : '';
    tabRegister.style.display = isAuthenticated ? 'none' : '';
    tabChangePassword.style.display = isAuthenticated ? '' : 'none';
}

function showAuthModal(defaultTab = null) {
    document.getElementById('auth-modal').style.display = 'flex';
    if (token) {
        switchAuthTab('changepass');
    } else {
        switchAuthTab(defaultTab || 'login');
    }
}

function hideAuthModal() {
    document.getElementById('auth-modal').style.display = 'none';
    document.getElementById('login-form').reset();
    document.getElementById('register-form').reset();
    document.getElementById('change-password-form').reset();
}

function switchAuthTab(tab) {
    const tabLogin = document.getElementById('tab-login');
    const tabRegister = document.getElementById('tab-register');
    const tabChangePassword = document.getElementById('tab-change-password');
    const loginForm = document.getElementById('login-form');
    const registerForm = document.getElementById('register-form');
    const changePasswordForm = document.getElementById('change-password-form');

    const tabs = { login: tabLogin, register: tabRegister, changepass: tabChangePassword };
    const forms = { login: loginForm, register: registerForm, changepass: changePasswordForm };

    Object.entries(tabs).forEach(([name, el]) => {
        el.classList.toggle('active', name === tab);
    });
    Object.entries(forms).forEach(([name, el]) => {
        const isActive = name === tab;
        el.classList.toggle('active', isActive);
        el.style.display = isActive ? 'block' : 'none';
    });
}

function formatApiError(err, fallback = 'Operation failed') {
    if (!err) return fallback;
    if (typeof err === 'string') return err;
    if (typeof err.detail === 'string') return err.detail;
    if (Array.isArray(err.detail)) {
        return err.detail.map(d => {
            const field = d.loc ? d.loc[d.loc.length - 1] : '';
            return field ? `• ${field}: ${d.msg}` : `• ${d.msg}`;
        }).join('\n');
    }
    if (typeof err.message === 'string') return err.message;
    return fallback;
}

async function handleLogin(e) {
    e.preventDefault();
    const usernameInput = document.getElementById('login-username').value;
    const passwordInput = document.getElementById('login-password').value;
    
    const formData = new URLSearchParams();
    formData.append('username', usernameInput);
    formData.append('password', passwordInput);
    
    try {
        const res = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: formData
        });
        
        if (res.ok) {
            const data = await res.json();
            token = data.access_token;
            localStorage.setItem('access_token', token);
            await checkAuthStatus();
            hideAuthModal();
            // Reload context
            loadLeagueTeams(selectedLeague);
        } else {
            const err = await res.json();
            alert(`Authentication failed:\n${formatApiError(err, 'Invalid credentials')}`);
        }
    } catch (e) {
        console.error(e);
        alert('Error contacting authentication server.');
    }
}

async function handleRegister(e) {
    e.preventDefault();
    const username = document.getElementById('reg-username').value;
    const email = document.getElementById('reg-email').value;
    const password = document.getElementById('reg-password').value;
    const role = document.getElementById('reg-role').value;
    
    try {
        const res = await fetch(`${API_BASE}/auth/register`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, email, password, role })
        });
        
        if (res.ok) {
            alert('Registration successful! Please log in.');
            switchAuthTab('login');
            // Auto-fill login username
            document.getElementById('login-username').value = username;
        } else {
            const err = await res.json();
            alert(`Registration failed:\n${formatApiError(err, 'Could not create account')}`);
        }
    } catch (e) {
        console.error(e);
        alert('Error contacting server during registration.');
    }
}

async function handleChangePassword(e) {
    e.preventDefault();
    const currentPassword = document.getElementById('current-password').value;
    const newPassword = document.getElementById('new-password').value;
    const confirmPassword = document.getElementById('confirm-password').value;

    if (newPassword !== confirmPassword) {
        alert('New password and confirmation do not match.');
        return;
    }

    try {
        const res = await fetch(`${API_BASE}/auth/change-password`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify({
                current_password: currentPassword,
                new_password: newPassword
            })
        });

        if (res.ok) {
            alert('Password updated successfully.');
            hideAuthModal();
        } else {
            const err = await res.json();
            alert(`Password change failed:\n${formatApiError(err, 'Could not change password')}`);
        }
    } catch (e) {
        console.error(e);
        alert('Error contacting authentication server.');
    }
}

// GraphQL team fetching
async function graphqlQuery(query, variables = {}) {
    const headers = { 'Content-Type': 'application/json' };
    if (token) {
        headers['Authorization'] = `Bearer ${token}`;
    }
    const res = await fetch(GRAPHQL_URL, {
        method: 'POST',
        headers,
        body: JSON.stringify({ query, variables })
    });
    const result = await res.json();
    return result.data;
}

async function loadLeagueTeams(league) {
    const query = `
        query GetTeams($league: String!) {
            leagueTeams(league: $league)
        }
    `;
    try {
        const data = await graphqlQuery(query, { league });
        const teams = data ? data.leagueTeams : [];
        
        // Populate selectors
        populateTeamSelects(teams);
    } catch (e) {
        console.error("Failed to load league teams via GraphQL", e);
    }
}

function populateTeamSelects(teams) {
    const homeSelect = document.getElementById('home-team-select');
    const awaySelect = document.getElementById('away-team-select');
    const profileSelect = document.getElementById('profile-team-select');
    const liveHomeSelect = document.getElementById('live-home-team-select');
    const liveAwaySelect = document.getElementById('live-away-team-select');
    const simHomeSelect = document.getElementById('sim-home-select');
    const simAwaySelect = document.getElementById('sim-away-select');
    
    const selects = [homeSelect, awaySelect, profileSelect, liveHomeSelect, liveAwaySelect, simHomeSelect, simAwaySelect];
    selects.forEach(select => {
        if (!select) return;
        select.innerHTML = '';
        teams.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t;
            opt.textContent = t.replace(/_/g, ' ');
            select.appendChild(opt);
        });
    });
    
    // Set default distinct selections if possible
    if (teams.length >= 2) {
        if (homeSelect) homeSelect.selectedIndex = 0;
        if (awaySelect) awaySelect.selectedIndex = 1;
        if (liveHomeSelect) liveHomeSelect.selectedIndex = 0;
        if (liveAwaySelect) liveAwaySelect.selectedIndex = 1;
        if (simHomeSelect) simHomeSelect.selectedIndex = 0;
        if (simAwaySelect) simAwaySelect.selectedIndex = 1;
    }
}

// setup Event Listeners
function setupEventListeners() {
    // Auth button click (login/register overlay or logout)
    document.getElementById('auth-btn').addEventListener('click', () => {
        if (token) {
            // Logout action
            localStorage.removeItem('access_token');
            token = null;
            checkAuthStatus();
            // Reload context
            loadLeagueTeams(selectedLeague);
        } else {
            showAuthModal();
        }
    });

    // Open account modal (change password tab) when logged in
    document.getElementById('user-display').addEventListener('click', () => {
        if (token) {
            showAuthModal('changepass');
        }
    });

    // Close auth modal
    document.getElementById('close-modal-btn').addEventListener('click', hideAuthModal);
    
    // Close modal on background click
    document.getElementById('auth-modal').addEventListener('click', (e) => {
        if (e.target === document.getElementById('auth-modal')) {
            hideAuthModal();
        }
    });

    // Switch tabs
    document.getElementById('tab-login').addEventListener('click', () => switchAuthTab('login'));
    document.getElementById('tab-register').addEventListener('click', () => switchAuthTab('register'));
    document.getElementById('tab-change-password').addEventListener('click', () => switchAuthTab('changepass'));

    // Forms
    document.getElementById('login-form').addEventListener('submit', handleLogin);
    document.getElementById('register-form').addEventListener('submit', handleRegister);
    document.getElementById('change-password-form').addEventListener('submit', handleChangePassword);
    
    // League picker in sandbox
    document.getElementById('league-select').addEventListener('change', (e) => {
        selectedLeague = e.target.value;
        loadLeagueTeams(selectedLeague);
    });
    
    // League picker in profile
    document.getElementById('profile-league-select').addEventListener('change', async (e) => {
        const league = e.target.value;
        const query = `
            query GetTeams($league: String!) {
                leagueTeams(league: $league)
            }
        `;
        const data = await graphqlQuery(query, { league });
        const teams = data ? data.leagueTeams : [];
        const profileSelect = document.getElementById('profile-team-select');
        profileSelect.innerHTML = '';
        teams.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t;
            opt.textContent = t.replace(/_/g, ' ');
            profileSelect.appendChild(opt);
        });
    });
    
    // Run prediction button
    document.getElementById('run-prediction-btn').addEventListener('click', runMatchPrediction);
    
    // Live match tab
    document.getElementById('live-league-select').addEventListener('change', (e) => {
        loadLeagueTeams(e.target.value);
    });
    document.getElementById('run-live-btn').addEventListener('click', runLivePrediction);
    
    // Chat stream buttons
    document.getElementById('new-chat-btn').addEventListener('click', createNewConversation);
    document.getElementById('chat-send-btn').addEventListener('click', sendChatMessage);
    document.getElementById('chat-input').addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendChatMessage();
        }
    });
    
    // Retrieve profile button
    document.getElementById('load-profile-btn').addEventListener('click', loadTeamProfile);

    // Best XI tab
    document.getElementById('best11-league-select').addEventListener('change', (e) => {
        const season = document.getElementById('best11-season-select')?.value || null;
        loadBest11Teams(e.target.value, season);
    });
    const best11SeasonSel = document.getElementById('best11-season-select');
    if (best11SeasonSel) {
        best11SeasonSel.addEventListener('change', (e) => {
            const league = document.getElementById('best11-league-select').value;
            loadBest11Teams(league, e.target.value || null);
        });
    }
    document.getElementById('predict-best11-btn').addEventListener('click', predictBest11);
    document.getElementById('run-scout-btn').addEventListener('click', scoutCandidates);

    // Simulator & Dossier tab
    const simLeagueSel = document.getElementById('sim-league-select');
    if (simLeagueSel) simLeagueSel.addEventListener('change', (e) => loadSimulatorTeams(e.target.value));
    const impactSlider = document.getElementById('sim-player-impact');
    if (impactSlider) {
        impactSlider.addEventListener('input', (e) => {
            const valEl = document.getElementById('sim-impact-val');
            if (valEl) valEl.textContent = Number(e.target.value).toFixed(2);
        });
    }
    const simBtn = document.getElementById('run-sim-btn');
    if (simBtn) simBtn.addEventListener('click', runWhatIfSimulation);
    const dossierBtn = document.getElementById('run-dossier-btn');
    if (dossierBtn) dossierBtn.addEventListener('click', generateScoutingDossier);

    // SaaS Workspace & API Keys tab
    const saveTierBtn = document.getElementById('saas-save-tier-btn');
    if (saveTierBtn) saveTierBtn.addEventListener('click', updateSaasTier);
    const createKeyBtn = document.getElementById('saas-create-key-btn');
    if (createKeyBtn) createKeyBtn.addEventListener('click', createSaasApiKey);
    
    // Contribute tab: league change → reload team selects
    document.getElementById('match-league-select').addEventListener('change', async (e) => {
        loadContributeTeams(e.target.value);
    });
    
    // Submit match record
    document.getElementById('submit-match-btn').addEventListener('click', submitMatchRecord);
    
    // Submit tactical analysis
    document.getElementById('submit-tactical-btn').addEventListener('click', submitTacticalAnalysis);
    
    // Submit team profile edit
    document.getElementById('submit-profile-btn').addEventListener('click', submitTeamProfileEdit);

    // Tactical Camera Vision tab
    initTacticalVisionControls();
}

// ─────────────────────────────────────────────────────────────────────────────
// Business Logic Functions
// ─────────────────────────────────────────────────────────────────────────────

// Match Predictions
async function runMatchPrediction() {
    const home = document.getElementById('home-team-select').value;
    const away = document.getElementById('away-team-select').value;
    const matchDate = document.getElementById('match-date').value;
    const container = document.getElementById('prediction-output-container');
    
    if (!token) {
        alert("You must login first using the QUICK LOGIN button to run predictions.");
        return;
    }
    
    container.innerHTML = `
        <div class="empty-state">
            <div class="empty-icon">⏳</div>
            <div>COMPUTING HYBRID PREDICTIONS...</div>
            <div class="empty-desc">Loading GNN edge features and executing LLM contextual analysis.</div>
        </div>
    `;
    
    try {
        const res = await fetch(`${API_BASE}/predictions`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify({
                home_team: home,
                away_team: away,
                match_date: matchDate
            })
        });
        
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Prediction request failed");
        }
        
        const data = await res.json();
        
        const rawRes = data.predicted_result;
        const verdict = (rawRes === 'H' || rawRes === 'Home Win') ? 'HOME WIN' : ((rawRes === 'A' || rawRes === 'Away Win') ? 'AWAY WIN' : 'DRAW');
        
        let maxProb = 0;
        if (data.probabilities) {
            maxProb = Math.max(data.probabilities.H || 0, data.probabilities.D || 0, data.probabilities.A || 0);
        }
        let confidenceRating = "Medium";
        if (maxProb >= 0.60) {
            confidenceRating = "High";
        } else if (maxProb < 0.45) {
            confidenceRating = "Low";
        }

        const breakdown = (data.analysis_breakdown && typeof data.analysis_breakdown === 'object')
            ? data.analysis_breakdown : null;
        let parsedJson = null;
        try {
            const p = JSON.parse(data.tactical_analysis);
            if (p && typeof p === 'object') parsedJson = p;
        } catch (e) { /* plain-text narrative */ }

        const isFallbackDump = parsedJson && (parsedJson.fallback === true || ('question' in parsedJson && 'kg_context' in parsedJson));
        const cleanNarrativeText = isFallbackDump
            ? 'Expert 2 SLM inference is temporarily unavailable. Showing Expert 1 (TEA-GNN) probabilities and Knowledge Graph scouting profiles.'
            : (data.tactical_analysis || '');

        let analysis;
        if ((parsedJson && !isFallbackDump) || breakdown) {
            analysis = {
                confidence_rating: confidenceRating,
                tactical_matchup_summary: (breakdown && breakdown.tactical_matchup_summary) || cleanNarrativeText,
                ...(!isFallbackDump && parsedJson ? parsedJson : {}),
                ...(breakdown || {}),
            };
            if (!analysis.prediction_verdict && parsedJson === null) {
                analysis.prediction_verdict = '';
            }
        } else {
            analysis = {
                prediction_verdict: '',
                confidence_rating: confidenceRating,
                tactical_matchup_summary: cleanNarrativeText,
            };
        }
        
        const probs = data.probabilities || { H: 0.33, D: 0.34, A: 0.33 };
        const homePct = Math.round(probs.H * 100) + '%';
        const drawPct = Math.round(probs.D * 100) + '%';
        const awayPct = Math.round(probs.A * 100) + '%';
        
        container.innerHTML = `
            <div class="pred-header-card">
                <div class="pred-title">
                    <span class="pred-vs">${home.replace(/_/g, ' ')} <span class="vs-divider">VS</span> ${away.replace(/_/g, ' ')}</span>
                    <span class="verdict-tag">${verdict}</span>
                </div>
                <div class="probability-container">
                    <div class="prob-row">
                        <span class="prob-label">HOME</span>
                        <div class="prob-bar-wrapper">
                            <div class="prob-bar-fill" style="width: ${homePct}"></div>
                        </div>
                        <span class="prob-val">${homePct}</span>
                    </div>
                    <div class="prob-row">
                        <span class="prob-label">DRAW</span>
                        <div class="prob-bar-wrapper">
                            <div class="prob-bar-fill" style="width: ${drawPct}"></div>
                        </div>
                        <span class="prob-val">${drawPct}</span>
                    </div>
                    <div class="prob-row">
                        <span class="prob-label">AWAY</span>
                        <div class="prob-bar-wrapper">
                            <div class="prob-bar-fill" style="width: ${awayPct}"></div>
                        </div>
                        <span class="prob-val">${awayPct}</span>
                    </div>
                </div>
            </div>

            <div class="analysis-grid">
                ${analysis.prediction_verdict ? `
                <div class="analysis-card full-width">
                    <div class="card-title">EXPERT THESIS</div>
                    <div class="card-body">
                        <p style="font-weight: 600; margin-bottom: 8px;">Confidence: <span class="accent-text">${esc(analysis.confidence_rating || confidenceRating)}</span></p>
                        <p>${esc(analysis.prediction_verdict)}</p>
                    </div>
                </div>` : ''}

                ${renderScouting(home, analysis.home_team_analysis)}
                ${renderScouting(away, analysis.away_team_analysis)}

                <div class="analysis-card full-width">
                    <div class="card-title">TACTICAL ENCOUNTER SUMMARY</div>
                    <div class="card-body">
                        <p style="white-space: pre-wrap;">${esc(analysis.tactical_matchup_summary || 'Analysis details not parsed.')}</p>
                    </div>
                </div>
            </div>
        `;
        
    } catch (e) {
        container.innerHTML = `
            <div class="empty-state" style="color: #ff3333">
                <div class="empty-icon">❌</div>
                <div>ERROR COMPUTING PREDICTION</div>
                <div class="empty-desc">${e.message}</div>
            </div>
        `;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Live Match Prediction — realtime in-match final-result prediction
// ─────────────────────────────────────────────────────────────────────────────

function liveNum(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    const v = el.value.trim();
    if (v === '') return null;
    const n = parseFloat(v);
    return isNaN(n) ? null : n;
}

async function runLivePrediction() {
    const home = document.getElementById('live-home-team-select').value;
    const away = document.getElementById('live-away-team-select').value;
    const container = document.getElementById('live-output-container');

    if (!token) {
        alert("You must login first to run live predictions.");
        showAuthModal();
        return;
    }
    if (!home || !away || home === away) {
        container.innerHTML = '<div class="empty-state"><div class="empty-icon">⚠️</div><div>PICK TWO DIFFERENT TEAMS</div></div>';
        return;
    }

    const payload = {
        home_team: home,
        away_team: away,
        minute: Math.min(90, Math.max(0, parseInt(document.getElementById('live-minute').value, 10) || 0)),
        home_goals: Math.max(0, parseInt(document.getElementById('live-home-goals').value, 10) || 0),
        away_goals: Math.max(0, parseInt(document.getElementById('live-away-goals').value, 10) || 0),
        home_xg: liveNum('live-home-xg'),
        away_xg: liveNum('live-away-xg'),
        home_shots: liveNum('live-home-shots'),
        away_shots: liveNum('live-away-shots'),
        home_sot: liveNum('live-home-sot'),
        away_sot: liveNum('live-away-sot'),
        home_corners: liveNum('live-home-corners'),
        away_corners: liveNum('live-away-corners'),
        home_fouls: liveNum('live-home-fouls'),
        away_fouls: liveNum('live-away-fouls'),
        home_yellows: liveNum('live-home-yellows'),
        away_yellows: liveNum('live-away-yellows'),
        home_reds: Math.max(0, parseInt(document.getElementById('live-home-reds').value, 10) || 0),
        away_reds: Math.max(0, parseInt(document.getElementById('live-away-reds').value, 10) || 0),
        explain: document.getElementById('live-explain').checked,
    };

    container.innerHTML = `
        <div class="empty-state">
            <div class="empty-icon">⏳</div>
            <div>COMPUTING LIVE PREDICTION...${payload.explain ? ' (LLM EXPLANATION)' : ''}</div>
            <div class="empty-desc">TEA-GNN prior + Bivariate Poisson conditioning on minute ${payload.minute}' ${payload.home_goals}-${payload.away_goals}.</div>
        </div>
    `;

    try {
        const res = await fetch(`${API_BASE}/predictions/live`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify(payload)
        });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Live prediction request failed");
        }
        const data = await res.json();
        renderLivePrediction(data);
    } catch (e) {
        container.innerHTML = `
            <div class="empty-state" style="color: #ff3333">
                <div class="empty-icon">❌</div>
                <div>ERROR COMPUTING LIVE PREDICTION</div>
                <div class="empty-desc">${esc(e.message)}</div>
            </div>
        `;
    }
}

function renderScouting(teamName, ta) {
    if (!ta || typeof ta !== 'object') return '';
    const strengths = Array.isArray(ta.strengths) ? ta.strengths.filter(Boolean) : [];
    const weaknesses = Array.isArray(ta.weaknesses) ? ta.weaknesses.filter(Boolean) : [];
    if (!strengths.length && !weaknesses.length) return '';
    const list = items => `<ul class="card-list">${items.map(s => `<li>${esc(s)}</li>`).join('')}</ul>`;
    return `
        <div class="analysis-card">
            <div class="card-title">${esc(String(teamName).replace(/_/g, ' ').toUpperCase())} SCOUTING</div>
            <div class="card-body">
                ${strengths.length ? `<p style="color: var(--accent); margin-bottom: 6px; font-weight: bold; font-size: 0.75rem;">STRENGTHS</p>${list(strengths)}` : ''}
                ${strengths.length && weaknesses.length ? '<div style="height:12px"></div>' : ''}
                ${weaknesses.length ? `<p style="color: #ff6600; margin-bottom: 6px; font-weight: bold; font-size: 0.75rem;">WEAKNESSES</p>${list(weaknesses)}` : ''}
            </div>
        </div>`;
}

function pct(v) {
    return Math.round((v || 0) * 100) + '%';
}

function fmtDelta(v) {
    const p = Math.round(Math.abs(v || 0) * 100);
    return (v >= 0 ? '+' : '-') + p + ' pts';
}

function renderLivePrediction(d) {
    const container = document.getElementById('live-output-container');
    const home = d.home_team.replace(/_/g, ' ');
    const away = d.away_team.replace(/_/g, ' ');
    const verdict = d.predicted_result === 'H' ? 'HOME WIN'
        : d.predicted_result === 'A' ? 'AWAY WIN' : 'DRAW';
    const probs = d.probabilities || { H: 0, D: 0, A: 0 };
    const pre = d.pre_match_probabilities || { H: 0, D: 0, A: 0 };
    const del = d.delta || {};
    const es = d.expected_final_score || {};

    const probRow = (label, val, deltaVal) => `
        <div class="prob-row">
            <span class="prob-label">${label}</span>
            <div class="prob-bar-wrapper">
                <div class="prob-bar-fill" style="width: ${pct(val)}"></div>
            </div>
            <span class="prob-val">${pct(val)} <span class="live-delta ${(deltaVal || 0) >= 0 ? 'up' : 'down'}">${fmtDelta(deltaVal)}</span></span>
        </div>`;

    const driverHtml = (d.key_drivers || []).map(drv => {
        const cls = drv.direction === 'over' ? 'driver-chip over' : drv.direction === 'under' ? 'driver-chip under' : 'driver-chip';
        const sideLabel = drv.side === 'home' ? home : away;
        return `<span class="${cls}" title="live ${drv.live}/min vs season ${drv.season_avg}/min">${esc(sideLabel)} ${esc(drv.label)} ${drv.direction === 'over' ? '▲' : '▼'} x${drv.pace}</span>`;
    }).join('');

    container.innerHTML = `
        <div class="pred-header-card">
            <div class="pred-title">
                <span class="pred-vs">${esc(home)} <span class="vs-divider">VS</span> ${esc(away)}</span>
                <span class="verdict-tag">LIVE ${d.minute}'</span>
            </div>
            <div class="live-score-line">
                <span class="live-score">${d.home_goals} - ${d.away_goals}</span>
                <span class="live-verdict ${d.predicted_result === 'H' ? 'verdict-home' : d.predicted_result === 'A' ? 'verdict-away' : ''}">${verdict}</span>
            </div>
            <div style="font-size: 0.65rem; color: var(--text-muted); padding: 0 14px 8px;">
                EXPECTED FINAL SCORE <b class="accent-text">${es.home ?? '?'} - ${es.away ?? '?'}</b>
                · BLENDED LIVE MODEL (${esc(d.source === 'live_model+llm' ? 'GNN + BIVARIATE POISSON + LLM' : 'GNN + BIVARIATE POISSON')}) · PRE-MATCH PRIOR ${pct(pre.H)}/${pct(pre.D)}/${pct(pre.A)}
            </div>
        </div>

        <div class="analysis-grid">
            <div class="analysis-card full-width">
                <div class="card-title">LIVE PROBABILITIES (DELTA VS PRE-MATCH)</div>
                <div class="card-body">
                    <div class="probability-container">
                        ${probRow('HOME', probs.H, del.H)}
                        ${probRow('DRAW', probs.D, del.D)}
                        ${probRow('AWAY', probs.A, del.A)}
                    </div>
                </div>
            </div>

            ${driverHtml ? `
            <div class="analysis-card full-width">
                <div class="card-title">LIVE STATE DRIVERS</div>
                <div class="card-body">
                    <div class="driver-row">${driverHtml}</div>
                </div>
            </div>` : ''}

            ${d.tactical_analysis || d.tactical_breakdown ? renderCoachAdvisor(d) : ''}
        </div>
    `;
}

// ── Coach Advisor (LLM) — structured rendering with plain-text fallback ──────

function parseCoachAdvisor(d) {
    let raw = d.tactical_breakdown || d.tactical_analysis;
    if (!raw) return null;
    if (typeof raw === 'object') return raw;
    let t = String(raw).trim().replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/, '');
    try { return JSON.parse(t); } catch (e) {}
    const s = t.indexOf('{');
    const e2 = t.lastIndexOf('}');
    if (s !== -1 && e2 > s) {
        try { return JSON.parse(t.slice(s, e2 + 1)); } catch (e2b) {}
    }
    return null;
}

function renderCoachAdvisor(d) {
    const bd = parseCoachAdvisor(d);
    const a = bd && bd.analysis;
    if (!a) {
        const rawText = typeof (d.tactical_analysis) === 'string' ? d.tactical_analysis : '';
        const degraded = (bd && (bd.note || bd.question)) ||
            (rawText.trim().startsWith('{') && !bd);
        const text = degraded ? '' : rawText;
        return `
            <div class="analysis-card full-width">
                <div class="card-title">COACH ADVISOR (LLM)</div>
                <div class="card-body">
                    ${degraded
                        ? `<p style="color: var(--text-muted);">Coach advisor narrative unavailable right now — live probabilities and drivers above are from the quantitative model.</p>`
                        : `<p style="white-space: pre-wrap;">${esc(text)}</p>`}
                </div>
            </div>`;
    }
    const why = Array.isArray(a.why) ? a.why : [];
    const recs = Array.isArray(a.coach_recommendations) ? a.coach_recommendations.slice(0, 4) : [];
    const intro = a.who_controls_now || '';
    const outlook = a.how_outlook_changed || '';
    const ms = bd.match_state;

    return `
        <div class="analysis-card full-width">
            <div class="card-title">⚡ COACH ADVISOR (LLM)${ms && ms.minute != null ? `<span class="card-badge">LIVE ${ms.minute}'${ms.score ? ' · ' + esc(ms.score) : ''}</span>` : ''}</div>
            <div class="card-body">
                ${intro ? `<div class="ca-intro">${esc(intro)}</div>` : ''}
                ${why.length ? `
                <div class="ca-section">
                    <div class="ca-label">LIVE SIGNALS — WHY</div>
                    <ul class="ca-why">${why.map(w => `<li>${esc(w)}</li>`).join('')}</ul>
                </div>` : ''}
                ${outlook ? `
                <div class="ca-section">
                    <div class="ca-label">HOW THE OUTLOOK CHANGED</div>
                    <p class="ca-text">${esc(outlook)}</p>
                </div>` : ''}
                ${recs.length ? `
                <div class="ca-section">
                    <div class="ca-label">COACH RECOMMENDATIONS</div>
                    <div class="ca-recs">${recs.map(r => `
                        <div class="ca-rec ${r.priority <= 2 ? 'high' : r.priority === 3 ? 'mid' : ''}">
                            <div class="ca-rec-head"><span class="ca-prio">P${r.priority}</span><span class="ca-action">${esc(r.action || '')}</span></div>
                            ${r.reason ? `<div class="ca-rec-reason">${esc(r.reason)}</div>` : ''}
                        </div>`).join('')}
                    </div>
                </div>` : ''}
            </div>
        </div>
    `;
}

// Conversations & Chatbot
async function loadConversations() {
    const listContainer = document.getElementById('conv-list-container');
    if (!token) {
        listContainer.innerHTML = '<div style="color: var(--text-muted); font-size: 0.65rem; text-align:center;">LOGIN REQUIRED</div>';
        return;
    }
    
    try {
        const res = await fetch(`${API_BASE}/chat/conversations`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
        if (res.ok) {
            conversations = await res.json();
            renderConversationsList();
        }
    } catch (e) {
        console.error(e);
    }
}

function renderConversationsList() {
    const listContainer = document.getElementById('conv-list-container');
    listContainer.innerHTML = '';
    
    conversations.forEach(c => {
        const btn = document.createElement('button');
        btn.className = `conv-item ${c.id === activeConversationId ? 'active' : ''}`;
        btn.textContent = `[${c.mode.toUpperCase()}] ${c.title}`;
        btn.addEventListener('click', () => selectConversation(c.id));
        listContainer.appendChild(btn);
    });
}

async function selectConversation(id) {
    activeConversationId = id;
    renderConversationsList();
    
    const messagesContainer = document.getElementById('chat-messages-container');
    messagesContainer.innerHTML = '<div class="empty-state"><div class="empty-icon">⏳</div><div>LOADING THREAD HISTORY...</div></div>';
    
    try {
        const res = await fetch(`${API_BASE}/chat/conversations/${id}/messages`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
        if (res.ok) {
            const messages = await res.json();
            renderMessages(messages);
        }
    } catch (e) {
        console.error(e);
    }
}

function renderMessages(messages) {
    const messagesContainer = document.getElementById('chat-messages-container');
    messagesContainer.innerHTML = '';
    
    if (messages.length === 0) {
        messagesContainer.innerHTML = '<div class="empty-state"><div>NO MESSAGES IN THIS THREAD</div><div class="empty-desc">Ask your first question below.</div></div>';
        return;
    }
    
    messages.forEach(m => {
        const div = document.createElement('div');
        div.className = `chat-msg ${m.sender}`;
        div.textContent = m.content;
        if (m.sender === 'assistant' && Array.isArray(m.sources) && m.sources.length > 0) {
            const chipRow = document.createElement('div');
            chipRow.className = 'chat-sources';
            m.sources.slice(0, 6).forEach(s => {
                const chip = document.createElement('span');
                chip.className = 'source-chip';
                chip.title = `${s.source_type || ''}${s.league ? ' | ' + s.league : ''}${s.season ? ' ' + s.season : ''}${s.team ? ' | ' + s.team : ''}`;
                chip.textContent = `[${s.ref || '?'}] ${s.title || s.source_type || 'source'}`;
                chipRow.appendChild(chip);
            });
            div.appendChild(chipRow);
        }
        messagesContainer.appendChild(div);
    });
    
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

async function createNewConversation() {
    if (!token) {
        alert("Please login first.");
        return;
    }
    
    const title = prompt("Enter thread title:", "Tactical Discussion");
    if (!title) return;
    
    try {
        const res = await fetch(`${API_BASE}/chat/conversations`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify({
                title: title,
                mode: 'general'
            })
        });
        if (res.ok) {
            const newConv = await res.json();
            activeConversationId = newConv.id;
            await loadConversations();
            selectConversation(newConv.id);
        }
    } catch (e) {
        console.error(e);
    }
}

async function sendChatMessage() {
    const input = document.getElementById('chat-input');
    const sendBtn = document.getElementById('chat-send-btn');
    const content = input.value.trim();
    if (!content) return;
    
    if (!token) {
        alert("Please login first to use the Tactical Chat.");
        showAuthModal();
        return;
    }
    
    input.disabled = true;
    sendBtn.disabled = true;
    sendBtn.textContent = '...';
    
    if (!activeConversationId) {
        const title = content.length > 25 ? content.substring(0, 25) + "..." : content;
        try {
            const res = await fetch(`${API_BASE}/chat/conversations`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${token}`
                },
                body: JSON.stringify({
                    title: title,
                    mode: 'general'
                })
            });
            if (res.ok) {
                const newConv = await res.json();
                activeConversationId = newConv.id;
                await loadConversations();
                selectConversation(newConv.id);
            } else {
                alert("Failed to initialize a new conversation thread.");
                input.disabled = false;
                sendBtn.disabled = false;
                sendBtn.textContent = 'SEND';
                return;
            }
        } catch (e) {
            console.error(e);
            alert("Error creating conversation thread.");
            input.disabled = false;
            sendBtn.disabled = false;
            sendBtn.textContent = 'SEND';
            return;
        }
    }
    
    input.value = '';
    
    const messagesContainer = document.getElementById('chat-messages-container');
    const userDiv = document.createElement('div');
    userDiv.className = 'chat-msg user';
    userDiv.textContent = content;
    messagesContainer.appendChild(userDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    
    const loaderDiv = document.createElement('div');
    loaderDiv.className = 'chat-msg assistant typing-indicator';
    loaderDiv.innerHTML = '<span></span><span></span><span></span>';
    messagesContainer.appendChild(loaderDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    
    try {
        const res = await fetch(`${API_BASE}/chat/conversations/${activeConversationId}/messages/stream`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify({ content })
        });
        if (res.ok && res.body) {
            loaderDiv.classList.remove('typing-indicator');
            loaderDiv.innerHTML = '';

            const stageBanner = document.createElement('div');
            stageBanner.className = 'sse-stage-pill';
            stageBanner.textContent = 'STAGE: CONNECTING...';
            const textBody = document.createElement('div');
            const citationsBar = document.createElement('div');
            citationsBar.style.marginTop = '8px';
            loaderDiv.appendChild(stageBanner);
            loaderDiv.appendChild(textBody);
            loaderDiv.appendChild(citationsBar);

            const reader = res.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const frames = buffer.split('\n\n');
                buffer = frames.pop() || '';
                for (const frame of frames) {
                    let evtType = 'message';
                    let dataLine = '';
                    for (const line of frame.split('\n')) {
                        if (line.startsWith('event:')) evtType = line.slice(6).trim();
                        else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
                    }
                    if (!dataLine) continue;
                    try {
                        const payload = JSON.parse(dataLine);
                        if (evtType === 'stage') {
                            stageBanner.textContent = `STAGE: ${String(payload.stage || '').toUpperCase().replace(/_/g, ' ')}`;
                        } else if (evtType === 'token') {
                            textBody.textContent += (payload.delta || '');
                            messagesContainer.scrollTop = messagesContainer.scrollHeight;
                        } else if (evtType === 'citations' && Array.isArray(payload.sources)) {
                            citationsBar.innerHTML = payload.sources
                                .slice(0, 6)
                                .map(s => `<span class="citation-chip">${esc(s.type || s.source || 'KB')}: ${esc(s.team || s.label || s.table || 'fact')}</span>`)
                                .join('');
                        } else if (evtType === 'done') {
                            stageBanner.textContent = `STREAM COMPLETE · ${String(payload.provider || 'rag').toUpperCase()}`;
                        } else if (evtType === 'error') {
                            textBody.textContent = `[Error: ${payload.detail || 'Stream failure'}]`;
                        }
                    } catch (_) { /* ignore malformed SSE frame */ }
                }
            }
        } else {
            // Fallback to synchronous POST if SSE stream unavailable
            const syncRes = await fetch(`${API_BASE}/chat/conversations/${activeConversationId}/messages`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${token}`
                },
                body: JSON.stringify({ content })
            });
            loaderDiv.classList.remove('typing-indicator');
            if (syncRes.ok) {
                const data = await syncRes.json();
                loaderDiv.textContent = data.content;
            } else {
                loaderDiv.textContent = "[Error: Failed to fetch response]";
            }
        }
    } catch (e) {
        console.error(e);
        loaderDiv.classList.remove('typing-indicator');
        loaderDiv.textContent = `[Error: ${e.message}]`;
    }
    
    input.disabled = false;
    sendBtn.disabled = false;
    sendBtn.textContent = 'SEND';
    input.focus();
    
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Retrieve Team profile via GraphQL
async function loadTeamProfile() {
    const teamName = document.getElementById('profile-team-select').value;
    const container = document.getElementById('team-profile-container');
    
    container.innerHTML = `
        <div class="panel-header">TACTICAL DOSSIER</div>
        <div class="panel-body">
            <div class="empty-state">
                <div class="empty-icon">⏳</div>
                <div>FETCHING DOSSIER VIA GRAPHQL...</div>
            </div>
        </div>
    `;
    
    const query = `
        query GetTeamProfile($name: String!) {
            teamProfile(name: $name) {
                name
                league
                totalMatches
                winRate
                drawRate
                lossRate
                cleanSheetRate
                avgGoalsHome
                avgGoalsAway
                avgXg
                avgXga
                avgShots
                avgShotsAgainst
                avgSot
                avgSotAgainst
                avgCorners
                avgFouls
                avgYellows
                attackTactic
                defenseTactic
                attackHeadline
                defenseHeadline
                strengths
                weaknesses
            }
        }
    `;
    
    try {
        const data = await graphqlQuery(query, { name: teamName });
        const p = data ? data.teamProfile : null;
        
        if (!p) {
            container.innerHTML = `
                <div class="panel-header">TACTICAL DOSSIER</div>
                <div class="panel-body">
                    <div class="empty-state">
                        <div class="empty-icon">⚠️</div>
                        <div>NO GRAPH DATA FOR THIS TEAM</div>
                    </div>
                </div>
            `;
            return;
        }
        
        container.innerHTML = `
            <div class="panel-header">TACTICAL DOSSIER - ${p.name.replace(/_/g, ' ').toUpperCase()}</div>
            <div class="panel-body">
                <div class="radar-stats-grid">
                    <div class="radar-stat-box">
                        <div class="radar-stat-label">WIN RATE</div>
                        <div class="radar-stat-val">${(p.winRate * 100).toFixed(1)}%</div>
                    </div>
                    <div class="radar-stat-box">
                        <div class="radar-stat-label">CLEAN SHEETS</div>
                        <div class="radar-stat-val">${(p.cleanSheetRate * 100).toFixed(1)}%</div>
                    </div>
                    <div class="radar-stat-box">
                        <div class="radar-stat-label">AVG xG</div>
                        <div class="radar-stat-val">${p.avgXg.toFixed(2)}</div>
                    </div>
                    <div class="radar-stat-box">
                        <div class="radar-stat-label">AVG xGA</div>
                        <div class="radar-stat-val">${p.avgXga.toFixed(2)}</div>
                    </div>
                </div>

                <div class="analysis-grid">
                    <div class="analysis-card">
                        <div class="card-title">ATTACK STRUCTURE</div>
                        <div class="card-body">
                            <p style="font-weight: 600; margin-bottom: 8px;" class="accent-text">${p.attackHeadline || 'Tactical build-up'}</p>
                            <p style="margin-bottom: 12px; font-size: 0.8rem; color: var(--text-muted);">${p.attackTactic || 'N/A'}</p>
                            <p style="color: var(--accent); margin-bottom: 6px; font-weight: bold; font-size: 0.75rem;">KEY STRENGTHS</p>
                            <ul class="card-list">
                                ${p.strengths.length ? p.strengths.map(s => `<li>${s}</li>`).join('') : '<li>Possession efficiency</li>'}
                            </ul>
                        </div>
                    </div>

                    <div class="analysis-card">
                        <div class="card-title">DEFENSIVE STRUCTURE</div>
                        <div class="card-body">
                            <p style="font-weight: 600; margin-bottom: 8px; color: #ff6600;">${p.defenseHeadline || 'Defense shape'}</p>
                            <p style="margin-bottom: 12px; font-size: 0.8rem; color: var(--text-muted);">${p.defenseTactic || 'N/A'}</p>
                            <p style="color: #ff6600; margin-bottom: 6px; font-weight: bold; font-size: 0.75rem;">VULNERABILITIES</p>
                            <ul class="card-list">
                                ${p.weaknesses.length ? p.weaknesses.map(w => `<li>${w}</li>`).join('') : '<li>High-line transitions</li>'}
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        `;
    } catch (e) {
        console.error(e);
        container.innerHTML = `
            <div class="panel-header">TACTICAL DOSSIER</div>
            <div class="panel-body">
                <div class="empty-state">
                    <div class="empty-icon">❌</div>
                    <div>ERROR RETRIEVING DOSSIER</div>
                    <div class="empty-desc">${e.message}</div>
                </div>
            </div>
        `;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Best XI Tab — Next-Season Preview (predicted XIs + subs, no fixture data)
// ─────────────────────────────────────────────────────────────────────────────

const BEST11_PREVIEW_LABEL = 'NEXT-SEASON PREVIEW';

async function loadBest11Teams(league, season = null) {
    const query = `query GetTeams($league: String!, $season: String) { leagueTeams(league: $league, season: $season) }`;
    const vars = season ? { league, season } : { league };
    const data = await graphqlQuery(query, vars);
    const teams = data ? data.leagueTeams : [];
    ['best11-home-team-select', 'best11-away-team-select'].forEach(sid => {
        const sel = document.getElementById(sid);
        sel.innerHTML = '';
        teams.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t;
            opt.textContent = t.replace(/_/g, ' ');
            sel.appendChild(opt);
        });
    });
    if (teams.length >= 2) {
        document.getElementById('best11-home-team-select').selectedIndex = 0;
        document.getElementById('best11-away-team-select').selectedIndex = 1;
    }
}

async function predictBest11() {
    const league = document.getElementById('best11-league-select').value;
    const seasonEl = document.getElementById('best11-season-select');
    const season = seasonEl && seasonEl.value.trim() ? seasonEl.value.trim() : null;
    const home = document.getElementById('best11-home-team-select').value;
    const away = document.getElementById('best11-away-team-select').value;
    const formationEl = document.getElementById('best11-formation-select');
    const formation = formationEl && formationEl.value ? formationEl.value : 'auto';
    const container = document.getElementById('best11-result-container');

    if (!home || !away || home === away) {
        container.innerHTML = '<div class="empty-state"><div class="empty-icon">⚠️</div><div>PICK TWO DIFFERENT TEAMS</div></div>';
        return;
    }
    container.innerHTML = `
        <div class="empty-state">
            <div class="empty-icon">⏳</div>
            <div>COMPUTING LINEUPS FOR ${home.replace(/_/g, ' ')} &amp; ${away.replace(/_/g, ' ')}</div>
            <div class="empty-desc">Season ${esc(season || 'AUTO')} · Formation ${esc(formation.toUpperCase())}</div>
        </div>
    `;

    const query = `
        query Best11($team: String!, $league: String!, $season: String, $formation: String!, $opponent: String) {
            best11(team: $team, league: $league, season: $season, formation: $formation, opponent: $opponent) {
                team leagueCode season formation error
                lineup { slot name position rating minutes flex
                         season { goals assists xg xa shots }
                         h2h { matches minutes goals assists xg xa shots } }
                captain
                subs { slot out in ratingDelta reason }
                notes
            }
        }
    `;
    try {
        const baseVars = { team: home, league, season, formation, opponent: away };
        const [homeData, awayData] = await Promise.all([
            graphqlQuery(query, baseVars),
            graphqlQuery(query, { ...baseVars, team: away, opponent: home }),
        ]);
        renderBest11Panels(
            homeData ? homeData.best11 : null,
            awayData ? awayData.best11 : null,
            home, away, formation);
    } catch (e) {
        console.error(e);
        container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div class="empty-icon">❌</div><div>ERROR COMPUTING PREVIEW</div><div class="empty-desc">${e.message}</div></div>`;
    }
}

function xiStrength(result) {
    if (!result || !result.lineup || !result.lineup.length) return null;
    const sum = result.lineup.reduce((acc, e) => acc + (e.rating || 0), 0);
    return sum / result.lineup.length;
}

function renderBest11Panels(homeResult, awayResult, homeTeam, awayTeam, formation) {
    const container = document.getElementById('best11-result-container');
    const homeStrength = xiStrength(homeResult);
    const awayStrength = xiStrength(awayResult);
    const seasonTag = (homeResult && homeResult.season) || (awayResult && awayResult.season) || 'AUTO';
    let verdictLine = '';
    if (homeStrength != null && awayStrength != null) {
        const diff = homeStrength - awayStrength;
        const margin = Math.abs(diff).toFixed(1);
        if (margin < 1.0) {
            verdictLine = `<span class="verdict-chip balanced">BALANCED</span><span class="verdict-margin">XI strength within ${margin} pts</span>`;
        } else {
            const fav = diff > 0 ? homeTeam.replace(/_/g, ' ') : awayTeam.replace(/_/g, ' ');
            verdictLine = `<span class="verdict-chip">${fav.toUpperCase()} FAVORED</span><span class="verdict-margin">XI strength edge +${margin} pts</span>`;
        }
    }
    const header = `
        <div class="pred-header-card">
            <div class="pred-title">
                <span class="pred-vs">${homeTeam.replace(/_/g, ' ')} <span class="vs-divider">VS</span> ${awayTeam.replace(/_/g, ' ')}</span>
                <span class="verdict-tag">SEASON ${esc(seasonTag)} · ${BEST11_PREVIEW_LABEL}</span>
            </div>
            <div class="verdict-row">${verdictLine}</div>
            <div style="font-size:0.65rem; color: var(--text-muted); padding: 0 14px 8px;">
                STRICT SINGLE-SEASON SQUAD · FORMATION ${esc(String(formation || 'AUTO').toUpperCase())} · ★ CAPTAIN
            </div>
        </div>
    `;
    container.innerHTML = header + `
        <div class="analysis-grid">
            ${predictionPanel(homeResult, homeTeam, awayTeam)}
            ${predictionPanel(awayResult, awayTeam, homeTeam)}
        </div>
    `;
}

function predictionPanel(result, teamName, opponent) {
    const label = teamName.replace(/_/g, ' ').toUpperCase();
    const oppName = opponent ? opponent.replace(/_/g, ' ') : '';
    if (!result) {
        return `<div class="analysis-card"><div class="card-title">${label}</div><div class="card-body" style="color:#ff3333">NO RESULT</div></div>`;
    }
    if (result.error) {
        return `<div class="analysis-card"><div class="card-title">${label}</div><div class="card-body" style="color:#ff6600">⚠ ${result.error}</div></div>`;
    }
    const order = ['GK', 'DF', 'MF', 'FW'];
    const slots = order
        .map(slot => {
            const entries = result.lineup.filter(e => e.slot === slot);
            if (!entries.length) return '';
            const chips = entries.map(e => {
                const star = e.name === result.captain ? ' <span class="captain-mark" title="captain">★</span>' : '';
                const flexMark = e.flex ? ' <span style="color:#ff6600" title="flex pick">▲</span>' : '';
                const s = e.season || {};
                const sLine = `season ${s.goals ?? 0}G ${s.assists ?? 0}A xG ${(s.xg ?? 0).toFixed(1)}`;
                return `<div class="xi-chip" title="${e.name} — ${e.rating.toFixed(0)}/100 · ${e.minutes} min · ${sLine}">${e.name}${star}${flexMark}<span class="xi-rating">${e.rating.toFixed(0)}</span></div>`;
            }).join('');
            return `<div class="xi-row"><span class="xi-slot">${slot}</span><span class="xi-chips">${chips}</span></div>`;
        })
        .join('');
    const h2hPlayers = result.lineup.filter(e => e.h2h && e.h2h.matches > 0);
    const h2hHtml = h2hPlayers.length
        ? `<div class="xi-h2h"><b>H2H VS ${oppName.toUpperCase()}</b> (${h2hPlayers[0].h2h.matches} ${h2hPlayers[0].h2h.matches === 1 ? 'meeting' : 'meetings'} this season)<br>${h2hPlayers.map(e =>
            `${e.name}: ${e.h2h.minutes} min · ${e.h2h.goals}G ${e.h2h.assists}A · xG ${e.h2h.xg.toFixed(2)}`).join('<br>')}</div>`
        : '';
    const subsHtml = (result.subs && result.subs.length)
        ? `<div class="xi-subs-title">SUGGESTED SUBS (${result.subs.length})</div>${result.subs.map(s => `
            <div class="sub-row">
                <span class="sub-out">${s.out}</span>
                <span class="sub-arrow">→</span>
                <b class="sub-in">${s.in}</b>
                <span class="sub-delta ${s.ratingDelta >= 0 ? 'up' : ''}">${s.ratingDelta >= 0 ? '+' : ''}${s.ratingDelta}</span>
                <div class="sub-reason">${s.reason}</div>
            </div>`).join('')}`
        : '';
    const notesHtml = result.notes && result.notes.length
        ? `<div class="xi-notes">${result.notes.map(n => `<div>• ${n}</div>`).join('')}</div>` : '';
    return `
        <div class="analysis-card">
            <div class="card-title">${label} <span class="accent-text" style="font-weight:400;">· ${result.formation} · SEASON ${esc(result.season || '')}</span></div>
            <div class="card-body">
                <div class="xi-grid">${slots}</div>
                ${h2hHtml}
                ${subsHtml}
                ${notesHtml}
            </div>
        </div>
    `;
}

// ─────────────────────────────────────────────────────────────────────────────
// Scouting Tab — Top-N Signing Candidates
// ─────────────────────────────────────────────────────────────────────────────

function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g,
        c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

const SCOUT_LEAGUE_LABELS = {
    all: 'ALL 5 LEAGUES',
    E0: 'PREMIER LEAGUE',
    SP1: 'LA LIGA',
    D1: 'BUNDESLIGA',
    I1: 'SERIE A',
    F1: 'LIGUE 1'
};

const SCOUT_KEY_STATS = {
    GK: ['saves', 'goalsConceded', 'appearances'],
    DF: ['tackles', 'interceptions', 'blocks', 'duelsWon'],
    MF: ['goals', 'assists', 'keyPasses', 'dribblesSuccess'],
    FW: ['goals', 'assists', 'shots', 'shotsOnTarget']
};
const SCOUT_STAT_LABELS = {
    appearances: 'APPS', minutes: 'MIN', goals: 'GOALS', assists: 'ASSISTS',
    shots: 'SHOTS', shotsOnTarget: 'SOT', saves: 'SAVES', goalsConceded: 'CONC',
    keyPasses: 'KEY PASSES', tackles: 'TACKLES', interceptions: 'INT',
    blocks: 'BLOCKS', duelsWon: 'DUELS', dribblesSuccess: 'DRIBBLES',
    yellowCards: 'YELLOWS', redCards: 'REDS', rating: 'RATING'
};

async function scoutCandidates() {
    const position = document.getElementById('scout-position-select').value;
    const league = document.getElementById('scout-league-select').value;
    const rawSeason = document.getElementById('scout-season').value.trim();
    const season = rawSeason || null;
    const youth = document.getElementById('scout-youth').checked;
    const refreshEl = document.getElementById('scout-refresh');
    const refresh = Boolean(refreshEl && refreshEl.checked);
    const top = Math.min(Math.max(parseInt(document.getElementById('scout-top').value, 10) || 5, 1), 20);
    const teamNeeding = document.getElementById('scout-exclude-team').value.trim() || null;
    const container = document.getElementById('scout-result-container');

    container.innerHTML = `
        <div class="empty-state">
            <div class="empty-icon">🔭</div>
            <div>SCANNING ${SCOUT_LEAGUE_LABELS[league] || league} · ${position} ${youth ? '· YOUTH ≤ 19' : ''}</div>
            <div class="empty-desc">${refresh ? 'Refreshing live API-Football shortlist stats…' : 'Instant scan from fused squad & disk scout cache…'}</div>
        </div>
    `;

    const query = `
        query Scout($position: String!, $league: String!, $season: String, $youth: Boolean!, $top: Int!, $teamNeeding: String, $refresh: Boolean!) {
            scout(position: $position, league: $league, season: $season,
                  youth: $youth, top: $top, teamNeeding: $teamNeeding, refresh: $refresh) {
                position season youth leagues poolSize top error
                candidates {
                    rank name team league position age nationality shirtNumber
                    stats { appearances minutes goals assists shots shotsOnTarget
                            saves goalsConceded keyPasses tackles interceptions
                            blocks duelsWon dribblesSuccess yellowCards redCards rating }
                    transfer { date type fromTeam toTeam }
                    score scoreBreakdown
                }
                notes
            }
        }
    `;
    try {
        const data = await graphqlQuery(query, { position, league, season, youth, top, teamNeeding, refresh });
        renderScoutResults(container, data ? data.scout : null);
    } catch (e) {
        console.error(e);
        container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div class="empty-icon">❌</div><div>ERROR RUNNING SCOUT</div><div class="empty-desc">${esc(e.message)}</div></div>`;
    }
}

function renderScoutResults(container, result) {
    if (!result) {
        container.innerHTML = '<div class="empty-state" style="color:#ff3333"><div class="empty-icon">❌</div><div>NO RESPONSE</div></div>';
        return;
    }
    if (result.error) {
        container.innerHTML = `<div class="empty-state" style="color:#ff6600"><div class="empty-icon">⚠️</div><div>${esc(result.error)}</div></div>`;
        return;
    }
    const candidates = result.candidates || [];
    if (!candidates.length) {
        container.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">🕳️</div>
                <div>NO CANDIDATES MATCHED</div>
                <div class="empty-desc">${esc((result.notes || []).join(' · '))}</div>
            </div>`;
        return;
    }
    const header = `
        <div class="pred-header-card">
            <div class="pred-title">
                <span class="pred-vs">${esc(result.position)} SCOUTING REPORT <span class="vs-divider">·</span> ${esc(SCOUT_LEAGUE_LABELS[result.leagues && result.leagues.length === 1 ? result.leagues[0] : 'all'] || '')}${result.youth ? ' <span class="verdict-tag">YOUTH ≤ 19</span>' : ''}</span>
                <span class="verdict-tag">POOL ${result.poolSize} · TOP ${result.top}</span>
            </div>
            <div style="font-size:0.65rem; color: var(--text-muted); padding: 0 14px 8px;">
                RANKED BY POSITION-SPECIFIC WEIGHTED SCORE · SEASON ${esc(result.season)} · ${esc((result.notes || []).join(' · '))}
            </div>
        </div>
    `;
    container.innerHTML = header + '<div class="analysis-grid">' +
        candidates.map(scoutCard).join('') + '</div>';
}

function scoutCard(c) {
    const s = c.stats || {};
    const key = (SCOUT_KEY_STATS[c.position] || []).filter(k => s[k] != null);
    const extras = Object.keys(SCOUT_STAT_LABELS)
        .filter(k => !key.includes(k) && s[k] != null);
    const statCell = (k) => {
        const v = s[k];
        const pretty = (typeof v === 'number' && !Number.isInteger(v)) ? v.toFixed(1) : v;
        return `<span class="scout-stat"><b>${pretty ?? '—'}</b><i>${SCOUT_STAT_LABELS[k]}</i></span>`;
    };
    const keyStats = key.length
        ? `<div class="scout-stats">${key.map(statCell).join('')}</div>`
        : '<div class="scout-stats"><span class="scout-stat muted">NO SEASON STATS (API-FOOTBALL)</span></div>';
    const extraStats = extras.length
        ? `<div class="scout-extras">${extras.map(statCell).join('')}</div>`
        : '';
    const fmtMetricLabel = (k) => k.replace(/_per90$/, ' / 90')
        .replace(/_/g, ' ');
    const breakdown = c.scoreBreakdown
        ? Object.entries(c.scoreBreakdown)
            .filter(([, v]) => v > 0.001)
            .sort((a, b) => {
                if (a[0] === 'style_fit') return -1;
                if (b[0] === 'style_fit') return 1;
                return b[1] - a[1];
            })
            .slice(0, 5)
            .map(([k, v]) => {
                if (k === 'style_fit') {
                    return `<span class="scout-metric fit" title="cosine similarity to your club's style profile">FIT <b>${(v * 100).toFixed(0)}%</b></span>`;
                }
                const pct = (v * 100).toFixed(1);
                return `<span class="scout-metric" title="${esc(k)}">${esc(fmtMetricLabel(k))} <b>+${pct}</b></span>`;
            })
            .join('')
        : '';
    const transfer = c.transfer
        ? `<div class="scout-transfer">${esc(c.transfer.date || '')} · <b>${esc(c.transfer.type || 'MOVE')}</b> ${esc(c.transfer.fromTeam || '?')} → ${esc(c.transfer.toTeam || '?')}</div>`
        : '';
    const shirt = c.shirtNumber != null ? ` · #${c.shirtNumber}` : '';
    const leagueName = c.league ? ` · ${esc(c.league.replace(/_/g, ' ').toUpperCase())}` : '';
    const nationality = c.nationality ? ` · ${esc(c.nationality)}` : '';
    const score = Math.max(0, Math.min(100, Number(c.score) || 0));
    return `
        <div class="analysis-card scout-card">
            <div class="card-title">
                <span class="scout-rank">#${c.rank}</span>
                ${esc(c.name)} <span class="scout-team">· ${esc(c.team.replace(/_/g, ' '))}</span>
            </div>
            <div class="card-body">
                <div class="scout-meta">${esc(c.position)}${shirt}${leagueName}${nationality}${c.age != null ? ` · ${c.age} YRS` : ''}</div>
                <div class="score-bar"><div class="score-fill" style="width:${score}%"></div><span class="score-val">${score.toFixed(0)}/100</span></div>
                ${keyStats}
                ${extraStats}
                ${breakdown ? `<div class="scout-breakdown">${breakdown}</div>` : ''}
                ${transfer}
            </div>
        </div>`;
}

// ─────────────────────────────────────────────────────────────────────────────
// Contribute Tab — Submission Functions
// ─────────────────────────────────────────────────────────────────────────────

function toggleSection(headerEl) {
    const body = headerEl.nextElementSibling;
    const isOpen = body.style.display !== 'none';
    body.style.display = isOpen ? 'none' : 'block';
    headerEl.textContent = (isOpen ? '▶' : '▼') + ' ' + headerEl.textContent.substring(2);
}

async function loadContributeTeams(league) {
    const selects = [
        'match-home-team', 'match-away-team',
        'tactical-home-team', 'tactical-away-team',
        'profile-edit-team'
    ];
    const query = `query GetTeams($league: String!) { leagueTeams(league: $league) }`;
    const data = await graphqlQuery(query, { league });
    const teams = data ? data.leagueTeams : [];
    selects.forEach(sid => {
        const sel = document.getElementById(sid);
        if (!sel) return;
        sel.innerHTML = '';
        teams.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t;
            opt.textContent = t.replace(/_/g, ' ');
            sel.appendChild(opt);
        });
    });
}

async function submitMatchRecord() {
    if (!token) {
        alert("Login required.");
        showAuthModal();
        return;
    }
    const statusEl = document.getElementById('match-submit-status');
    const btn = document.getElementById('submit-match-btn');
    if (!statusEl || !btn) return;
    btn.disabled = true;
    btn.textContent = 'SUBMITTING...';
    statusEl.style.display = 'block';
    statusEl.innerHTML = '<div style="color:#0096ff;padding:8px;border:1px solid #0096ff">⏳ Processing...</div>';
    const get = id => { const el = document.getElementById(id); return el ? el.value : ''; };
    const getInt = id => { const el = document.getElementById(id); if(!el){return 0;} const v = parseInt(el.value); return isNaN(v) ? 0 : v; };
    const getFloat = id => { const v = get(id); return v ? parseFloat(v) : null; };
    const payload = {
        home_team: get('match-home-team'), away_team: get('match-away-team'),
        match_date: get('match-submit-date'),
        league: get('match-league-select'), season: get('match-season'),
        home_goals: getInt('match-fthg'), away_goals: getInt('match-ftag'),
        home_ht_goals: getInt('match-hthg'), away_ht_goals: getInt('match-htag'),
        home_xg: getFloat('match-home-xg'), away_xg: getFloat('match-away-xg'),
        home_shots: getInt('match-hs'), away_shots: getInt('match-as'),
        home_sot: getInt('match-hst'), away_sot: getInt('match-ast'),
        home_corners: getInt('match-hc'), away_corners: getInt('match-ac'),
        home_fouls: getInt('match-hf'), away_fouls: getInt('match-af'),
        home_yellows: getInt('match-hy'), away_yellows: getInt('match-ay'),
        home_reds: getInt('match-hr'), away_reds: getInt('match-ar'),
    };
    try {
        const res = await fetch(`${API_BASE}/submissions/match`, {
            method: 'POST', headers: {'Content-Type':'application/json','Authorization':`Bearer ${token}`},
            body: JSON.stringify(payload)
        });
        if (res.ok) {
            const data = await res.json();
            statusEl.innerHTML = `<div class="status-banner success">✓ MATCH RECORD SUBMITTED — PENDING ADMIN REVIEW<br><small>ID #${data.id} | ${data.home_team} vs ${data.away_team} | ${data.match_date}</small></div>`;
        } else {
            const text = await res.text();
            let errMsg = text.substring(0, 200);
            try { const err = JSON.parse(text); errMsg = err.detail || errMsg; } catch (_) {}
            statusEl.innerHTML = `<div class="status-banner error">✗ ${errMsg}</div>`;
        }
    } catch(e) {
        statusEl.innerHTML = `<div class="status-banner error">✗ Network error: ${e.message}</div>`;
    }
    btn.disabled = false;
    btn.textContent = 'SUBMIT MATCH RECORD';
}

async function submitTacticalAnalysis() {
    if (!token) { alert("Login required."); showAuthModal(); return; }
    const get = id => document.getElementById(id).value;
    const analysisText = get('tactical-analysis-text');
    const statusEl = document.getElementById('tactical-submit-status');
    const btn = document.getElementById('submit-tactical-btn');
    if (analysisText.length < 20) {
        statusEl.innerHTML = '<div class="status-banner error">✗ Analysis must be at least 20 characters</div>';
        return;
    }
    const payload = {
        home_team: get('tactical-home-team'), away_team: get('tactical-away-team'),
        match_date: get('tactical-match-date'), analysis_text: analysisText
    };
    btn.disabled = true; btn.textContent = 'SUBMITTING...';
    statusEl.innerHTML = '<span style="color:#0096ff">⏳ Processing...</span>';
    try {
        const res = await fetch(`${API_BASE}/submissions/tactical-analysis`, {
            method: 'POST', headers: {'Content-Type':'application/json','Authorization':`Bearer ${token}`},
            body: JSON.stringify(payload)
        });
        if (res.ok) {
            const data = await res.json();
            statusEl.innerHTML = `<div class="status-banner success">✓ TACTICAL ANALYSIS SUBMITTED — PENDING ADMIN REVIEW<br><small>ID #${data.id} | ${data.home_team} vs ${data.away_team}</small></div>`;
        } else {
            let errMsg = 'Submission failed';
            try { const err = await res.json(); errMsg = err.detail || errMsg; } catch (_) {}
            statusEl.innerHTML = `<div class="status-banner error">✗ ${errMsg}</div>`;
        }
    } catch(e) { statusEl.innerHTML = `<div class="status-banner error">✗ Network error: ${e.message}</div>`; }
    btn.disabled = false; btn.textContent = 'SUBMIT ANALYSIS';
}

async function submitTeamProfileEdit() {
    if (!token) { alert("Login required."); showAuthModal(); return; }
    const get = id => document.getElementById(id).value || null;
    const payload = {
        team_name: get('profile-edit-team'),
        suggested_attack_tactic: get('profile-attack-tactic'),
        suggested_defense_tactic: get('profile-defense-tactic'),
        suggested_attack_headline: get('profile-attack-headline'),
        suggested_defense_headline: get('profile-defense-headline'),
        suggested_strengths: get('profile-strengths'),
        suggested_weaknesses: get('profile-weaknesses'),
    };
    const hasField = (payload.suggested_attack_tactic || payload.suggested_defense_tactic
        || payload.suggested_attack_headline || payload.suggested_defense_headline
        || payload.suggested_strengths || payload.suggested_weaknesses);
    if (!hasField) {
        document.getElementById('profile-submit-status').innerHTML = '<div class="status-banner error">✗ Fill at least one tactical field</div>';
        return;
    }
    const statusEl = document.getElementById('profile-submit-status');
    const btn = document.getElementById('submit-profile-btn');
    btn.disabled = true; btn.textContent = 'SUBMITTING...';
    statusEl.innerHTML = '<span style="color:#0096ff">⏳ Processing...</span>';
    try {
        const res = await fetch(`${API_BASE}/submissions/team-profile`, {
            method: 'POST', headers: {'Content-Type':'application/json','Authorization':`Bearer ${token}`},
            body: JSON.stringify(payload)
        });
        if (res.ok) {
            const data = await res.json();
            statusEl.innerHTML = `<div class="status-banner success">✓ TEAM PROFILE EDIT SUBMITTED — PENDING ADMIN REVIEW<br><small>ID #${data.id} | Team: ${data.team_name}</small></div>`;
        } else {
            let errMsg = 'Submission failed';
            try { const err = await res.json(); errMsg = err.detail || errMsg; } catch (_) {}
            statusEl.innerHTML = `<div class="status-banner error">✗ ${errMsg}</div>`;
        }
    } catch(e) { statusEl.innerHTML = `<div class="status-banner error">✗ Network error: ${e.message}</div>`; }
    btn.disabled = false; btn.textContent = 'SUBMIT PROFILE EDIT';
}

// ─────────────────────────────────────────────────────────────────────────────
// Automated MLOps Pipeline & Scheduler Control Center (Zero-CLI UI)
// ─────────────────────────────────────────────────────────────────────────────

function initMlopsControlPanel() {
    refreshMlopsStatus();
    loadShadowAndLedger();
    if (mlopsPollTimer) clearInterval(mlopsPollTimer);
    mlopsPollTimer = setInterval(refreshMlopsStatus, 3000);
}

async function refreshMlopsStatus() {
    if (!token) return;
    try {
        const [schedRes, statusRes] = await Promise.all([
            fetch(`${API_BASE}/jobs/scheduler/status`, { headers: { 'Authorization': `Bearer ${token}` } }),
            fetch(`${API_BASE}/jobs/pipeline/status`, { headers: { 'Authorization': `Bearer ${token}` } }),
        ]);

        if (schedRes.ok) {
            const sched = await schedRes.json();
            currentSchedulerEnabled = !!sched.enabled;
            const stateEl = document.getElementById('mlops-scheduler-state');
            const nextEl = document.getElementById('mlops-scheduler-next');
            const intervalInput = document.getElementById('mlops-interval-hours');
            const toggleBtn = document.getElementById('mlops-toggle-scheduler-btn');
            if (stateEl) {
                stateEl.innerHTML = sched.enabled
                    ? `<span style="color: var(--accent);">● AUTO-SCHEDULER ACTIVE (every ${sched.interval_hours}h)</span>`
                    : `<span style="color: #ff6600;">⏸ AUTO-SCHEDULER PAUSED</span>`;
            }
            if (nextEl) {
                nextEl.textContent = sched.next_scheduled_run
                    ? `NEXT RUN: ${sched.next_scheduled_run.replace('T', ' ').substring(0, 19)}`
                    : '';
            }
            if (intervalInput && document.activeElement !== intervalInput) {
                intervalInput.value = sched.interval_hours || 24;
            }
            if (toggleBtn) {
                toggleBtn.textContent = sched.enabled ? 'UPDATE / PAUSE' : 'ENABLE SCHEDULE';
            }
        }

        if (statusRes.ok) {
            const st = await statusRes.json();
            const labelEl = document.getElementById('mlops-job-label');
            const pctEl = document.getElementById('mlops-job-progress-text');
            const barEl = document.getElementById('mlops-job-progress-bar');
            const logsEl = document.getElementById('mlops-job-logs');

            if (labelEl) {
                const stepStr = st.step ? ` [Step ${st.step}: ${esc(st.step_name || '')}]` : '';
                const elapsedStr = st.elapsed_s ? ` (${st.elapsed_s}s)` : '';
                labelEl.innerHTML = `JOB STATUS: <b>${esc(st.status)}</b>${stepStr}${elapsedStr}`;
            }
            if (pctEl) pctEl.textContent = `${st.progress_pct || 0}%`;
            if (barEl) barEl.style.width = `${st.progress_pct || 0}%`;
            if (logsEl && Array.isArray(st.recent_logs) && st.recent_logs.length > 0) {
                logsEl.textContent = st.recent_logs.join('\n');
                logsEl.scrollTop = logsEl.scrollHeight;
            }
        }
    } catch (e) {
        console.error('Failed polling MLOps status:', e);
    }
}

async function toggleAutoScheduler() {
    if (!token) return;
    const intervalInput = document.getElementById('mlops-interval-hours');
    const hrs = parseFloat(intervalInput ? intervalInput.value : '24') || 24;
    try {
        const res = await fetch(`${API_BASE}/jobs/scheduler/config`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ enabled: !currentSchedulerEnabled, interval_hours: hrs }),
        });
        if (res.ok) {
            await refreshMlopsStatus();
        }
    } catch (e) {
        console.error('Error configuring scheduler:', e);
    }
}

async function triggerFullPipeline() {
    if (!token) return;
    try {
        const res = await fetch(`${API_BASE}/jobs/pipeline/trigger`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ sync_db: true, gnn_model: 'TEA-GNN', gnn_epochs: 100 }),
        });
        const data = await res.json();
        if (!res.ok) {
            alert(`Could not start pipeline: ${data.detail || 'Error'}`);
        }
        await refreshMlopsStatus();
    } catch (e) {
        alert(`Error starting pipeline: ${e.message}`);
    }
}

async function triggerAutoScrapeEval() {
    if (!token) return;
    try {
        const res = await fetch(`${API_BASE}/jobs/eval/trigger`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ rag_limit: 10, pred_limit: 15, skip_scrape: false }),
        });
        const data = await res.json();
        if (!res.ok) {
            alert(`Could not start Auto-Scrape & Eval: ${data.detail || 'Error'}`);
        }
        await refreshMlopsStatus();
    } catch (e) {
        alert(`Error starting eval job: ${e.message}`);
    }
}

async function triggerSelectedStep() {
    if (!token) return;
    const stepSel = document.getElementById('mlops-step-select');
    const stepId = stepSel ? parseInt(stepSel.value, 10) : 1;
    try {
        const res = await fetch(`${API_BASE}/jobs/pipeline/step/${stepId}?sync_db=true`, {
            method: 'POST',
            headers: { 'Authorization': `Bearer ${token}` },
        });
        const data = await res.json();
        if (!res.ok) {
            alert(`Could not start Step ${stepId}: ${data.detail || 'Error'}`);
        }
        await refreshMlopsStatus();
    } catch (e) {
        alert(`Error triggering Step ${stepId}: ${e.message}`);
    }
}

async function triggerHotReload() {
    if (!token) return;
    try {
        const res = await fetch(`${API_BASE}/admin/reload`, {
            method: 'POST',
            headers: { 'Authorization': `Bearer ${token}` },
        });
        const data = await res.json();
        const logsEl = document.getElementById('mlops-job-logs');
        if (logsEl) {
            logsEl.textContent += `\n[HOT-RELOAD] ${JSON.stringify(data)}`;
            logsEl.scrollTop = logsEl.scrollHeight;
        }
    } catch (e) {
        alert(`Hot-reload error: ${e.message}`);
    }
}

async function cancelActivePipelineJob() {
    if (!token) return;
    try {
        await fetch(`${API_BASE}/jobs/pipeline/cancel`, {
            method: 'POST',
            headers: { 'Authorization': `Bearer ${token}` },
        });
        await refreshMlopsStatus();
    } catch (e) {
        console.error(e);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Supervisor Queue
// ─────────────────────────────────────────────────────────────────────────────

async function fetchSupervisorQueue() {
    if (!token) return;
    const container = document.getElementById('queue-container');
    const countEl = document.getElementById('queue-count');
    container.innerHTML = '<div class="empty-state"><div class="empty-icon">⏳</div><div>LOADING QUEUE...</div></div>';
    try {
        const res = await fetch(`${API_BASE}/supervisor/submissions`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
        if (!res.ok) {
            const errText = await res.text();
            const msg = res.status === 403 ? 'PERMISSION DENIED — Supervisor role required'
                       : res.status === 401 ? 'SESSION EXPIRED — Please login again'
                       : `SERVER ERROR ${res.status}: ${errText.substring(0, 100)}`;
            container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div class="empty-icon">❌</div><div>${msg}</div></div>`;
            return;
        }
        const items = await res.json();
        countEl.textContent = `${items.length} ITEM${items.length !== 1 ? 'S' : ''}`;
        if (items.length === 0) {
            container.innerHTML = '<div class="empty-state"><div class="empty-icon">⚡</div><div>NO PENDING SUBMISSIONS</div><div class="empty-desc">All user submissions have been reviewed.</div></div>';
            return;
        }
        renderQueueCards(items);
    } catch(e) { container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div class="empty-icon">❌</div><div>ERROR</div><div class="empty-desc">${e.message}</div></div>`; }
}

function renderQueueCards(items) {
    const container = document.getElementById('queue-container');
    container.innerHTML = '';
    items.forEach(item => {
        const typeLabel = item.type === 'match_submission' ? 'MATCH RECORD'
            : item.type === 'tactical_analysis' ? 'TACTICAL ANALYSIS' : 'TEAM PROFILE';
        const typeClass = item.type === 'match_submission' ? 'match'
            : item.type === 'tactical_analysis' ? 'tactical' : 'profile';
        const detailsHtml = Object.entries(item.details || {}).filter(([,v]) => v != null).map(([k,v]) => `<div class="detail-row"><span class="detail-key">${k.replace(/_/g,' ').toUpperCase()}</span><span class="detail-val">${String(v).substring(0,120)}</span></div>`).join('');

        const card = document.createElement('div');
        card.className = 'queue-card';
        card.id = `queue-card-${item.id}`;
        card.innerHTML = `
            <div class="card-header">
                <span class="type-badge ${typeClass}">${typeLabel}</span>
                <span class="card-summary">${item.summary}</span>
                <span class="card-by">by <b>${item.username}</b></span>
            </div>
            <div class="card-details">${detailsHtml}</div>
            <div class="review-actions">
                <textarea class="tech-textarea admin-notes" placeholder="Admin notes (optional)..." rows="2"></textarea>
                <div class="review-btns">
                    <button class="tech-btn approve-btn" data-id="${item.id}" data-type="${item.type}">✓ APPROVE</button>
                    <button class="tech-btn reject-btn" data-id="${item.id}" data-type="${item.type}">✗ REJECT</button>
                </div>
            </div>
        `;
        container.appendChild(card);

        card.querySelector('.approve-btn').addEventListener('click', () => handleReview(item.id, item.type, 'approved', card));
        card.querySelector('.reject-btn').addEventListener('click', () => handleReview(item.id, item.type, 'rejected', card));
    });
}

async function handleReview(submissionId, submissionType, status, cardEl) {
    const notesTa = cardEl.querySelector('.admin-notes');
    const adminNotes = notesTa ? notesTa.value || null : null;
    try {
        const res = await fetch(`${API_BASE}/supervisor/submissions/${submissionId}/review?type=${submissionType}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ status, admin_notes: adminNotes })
        });
        if (res.ok) {
            cardEl.style.opacity = '0';
            setTimeout(() => {
                cardEl.remove();
                const remaining = document.querySelectorAll('.queue-card').length;
                document.getElementById('queue-count').textContent = `${remaining} ITEM${remaining !== 1 ? 'S' : ''}`;
                if (remaining === 0) {
                    document.getElementById('queue-container').innerHTML = '<div class="empty-state"><div class="empty-icon">⚡</div><div>NO PENDING SUBMISSIONS</div><div class="empty-desc">All user submissions have been reviewed.</div></div>';
                }
            }, 300);
        } else {
            const err = await res.json();
            const errDiv = document.createElement('div');
            errDiv.className = 'review-error';
            errDiv.textContent = `Error: ${err.detail || 'Review failed'}`;
            cardEl.appendChild(errDiv);
        }
    } catch(e) {
        const errDiv = document.createElement('div');
        errDiv.className = 'review-error';
        errDiv.textContent = `Error: ${e.message}`;
        cardEl.appendChild(errDiv);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Enterprise SaaS: What-If Tactical Simulator & Pre-Match Scouting Dossier
// ─────────────────────────────────────────────────────────────────────────────

let latestDossierMarkdown = '';
let latestDossierFilename = 'pre_match_dossier.md';

async function loadSimulatorTeams(league) {
    const query = `query GetTeams($league: String!) { leagueTeams(league: $league) }`;
    try {
        const data = await graphqlQuery(query, { league });
        const teams = data ? data.leagueTeams : [];
        ['sim-home-select', 'sim-away-select'].forEach((sid, idx) => {
            const sel = document.getElementById(sid);
            if (!sel) return;
            sel.innerHTML = '';
            teams.forEach(t => {
                const opt = document.createElement('option');
                opt.value = t;
                opt.textContent = t.replace(/_/g, ' ');
                sel.appendChild(opt);
            });
            if (teams.length >= 2) sel.selectedIndex = idx;
        });
    } catch (e) {
        console.error('Failed loading simulator teams:', e);
    }
}

async function runWhatIfSimulation() {
    if (!token) {
        alert('Please authenticate to run simulations.');
        showAuthModal();
        return;
    }
    const container = document.getElementById('simulator-result-container');
    const payload = {
        home_team: document.getElementById('sim-home-select').value,
        away_team: document.getElementById('sim-away-select').value,
        home_formation: document.getElementById('sim-home-formation').value,
        away_formation: document.getElementById('sim-away-formation').value,
        tactical_preset: document.getElementById('sim-preset').value,
        key_player_impact: parseFloat(document.getElementById('sim-player-impact').value || '0'),
    };
    if (!payload.home_team || !payload.away_team || payload.home_team === payload.away_team) {
        container.innerHTML = '<div class="empty-state"><div class="empty-icon">⚠️</div><div>SELECT TWO DIFFERENT TEAMS</div></div>';
        return;
    }
    container.innerHTML = '<div class="empty-state"><div class="empty-icon">⏳</div><div>RUNNING FINE-TUNED SLM TACTICAL SYNTHESIS...</div><div class="empty-desc">Computing GNN log-odds shift and generating live tactical commentary from your SLM.</div></div>';
    try {
        const res = await fetch(`${API_BASE}/predictions/simulate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div>${esc(formatApiError(data))}</div></div>`;
            return;
        }
        const sp = data.simulated_probabilities || {};
        const dp = data.probability_deltas || {};
        const deltaClass = data.expected_points_delta >= 0 ? 'delta-pos' : 'delta-neg';
        const fmtPct = v => `${((Number(v) || 0) * 100).toFixed(1)}%`;
        const fmtDelta = v => `${Number(v) >= 0 ? '+' : ''}${(Number(v) * 100).toFixed(1)}%`;

        container.innerHTML = `
            <div class="pred-header-card">
                <div class="pred-title">
                    <span class="pred-vs">${esc(data.home_team)} (${esc(data.home_formation)}) <span class="vs-divider">VS</span> ${esc(data.away_team)} (${esc(data.away_formation)})</span>
                    <span class="verdict-tag">${esc(data.tactical_preset.toUpperCase())} · SLM (${esc((data.llm_provider || 'vllm').toUpperCase())})</span>
                </div>
                <div class="verdict-row">
                    <span class="verdict-chip">${data.expected_points_simulated.toFixed(3)} xPts</span>
                    <span class="${deltaClass}">Delta: ${data.expected_points_delta >= 0 ? '+' : ''}${data.expected_points_delta.toFixed(3)} xPts</span>
                    <span class="verdict-margin">xG: ${data.expected_goals.home_xg} – ${data.expected_goals.away_xg}</span>
                </div>
                <div style="font-size:0.8rem; padding:6px 14px 10px; color:var(--text-bright);">${esc(data.recommendation)}</div>
            </div>
            <div class="analysis-grid">
                <div class="analysis-card">
                    <div class="card-title">COUNTERFACTUAL PROBABILITIES</div>
                    <div class="card-body">
                        <div class="detail-row"><span class="detail-key">HOME WIN (H)</span><span class="detail-val">${fmtPct(sp.H)} <small class="${dp.H >= 0 ? 'delta-pos' : 'delta-neg'}">(${fmtDelta(dp.H)})</small></span></div>
                        <div class="detail-row"><span class="detail-key">DRAW (D)</span><span class="detail-val">${fmtPct(sp.D)} <small>(${fmtDelta(dp.D)})</small></span></div>
                        <div class="detail-row"><span class="detail-key">AWAY WIN (A)</span><span class="detail-val">${fmtPct(sp.A)} <small>(${fmtDelta(dp.A)})</small></span></div>
                    </div>
                </div>
                <div class="analysis-card">
                    <div class="card-title">TACTICAL TRADE-OFFS</div>
                    <div class="card-body">
                        <p style="color:var(--accent); font-size:0.75rem; font-weight:700;">STRENGTHS GAINED</p>
                        <ul class="card-list">${(data.tactical_tradeoffs.strengths_gained || []).map(s => `<li>${esc(s)}</li>`).join('')}</ul>
                        <p style="color:#ff6600; font-size:0.75rem; font-weight:700; margin-top:8px;">VULNERABILITIES EXPOSED</p>
                        <ul class="card-list">${(data.tactical_tradeoffs.vulnerabilities_exposed || []).map(v => `<li>${esc(v)}</li>`).join('')}</ul>
                    </div>
                </div>
            </div>
        `;
    } catch (e) {
        container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div>${esc(e.message)}</div></div>`;
    }
}

async function generateScoutingDossier() {
    if (!token) {
        alert('Please authenticate to generate dossiers.');
        showAuthModal();
        return;
    }
    const container = document.getElementById('simulator-result-container');
    const payload = {
        home_team: document.getElementById('sim-home-select').value,
        away_team: document.getElementById('sim-away-select').value,
        league: document.getElementById('sim-league-select').value,
    };
    if (!payload.home_team || !payload.away_team || payload.home_team === payload.away_team) {
        container.innerHTML = '<div class="empty-state"><div class="empty-icon">⚠️</div><div>SELECT TWO DIFFERENT TEAMS</div></div>';
        return;
    }
    container.innerHTML = '<div class="empty-state"><div class="empty-icon">⏳</div><div>AUTHORING LIVE SLM SCOUTING DOSSIER...</div><div class="empty-desc">Running counterfactual formation sweep + fine-tuned SLM executive synthesis.</div></div>';
    try {
        const res = await fetch(`${API_BASE}/predictions/dossier`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div>${esc(formatApiError(data))}</div></div>`;
            return;
        }
        latestDossierMarkdown = data.executive_markdown || '';
        latestDossierFilename = `${payload.home_team}_vs_${payload.away_team}_dossier.md`.replace(/\s+/g, '_');
        const opt = data.optimal_formation_simulation || {};

        container.innerHTML = `
            <div class="pred-header-card">
                <div class="pred-title">
                    <span class="pred-vs">PRE-MATCH DOSSIER: ${esc(data.home_team)} VS ${esc(data.away_team)}</span>
                    <span class="verdict-tag">SLM · ${esc((data.llm_provider || 'vllm').toUpperCase())}</span>
                    <button class="tech-btn accent-border" onclick="downloadDossierMarkdown()">⬇ DOWNLOAD .MD</button>
                </div>
                <div class="verdict-row">
                    <span class="verdict-chip">OPTIMAL: ${esc(opt.home_formation || '4-3-3')} (${esc(opt.tactical_preset || 'balanced')})</span>
                    <span class="delta-pos">${Number(opt.expected_points_simulated || 0).toFixed(3)} xPts</span>
                </div>
            </div>
            <div class="analysis-card" style="margin-bottom:12px;">
                <div class="card-title">EXECUTIVE MARKDOWN BRIEFING</div>
                <div class="card-body">
                    <pre class="dossier-pre">${esc(latestDossierMarkdown)}</pre>
                </div>
            </div>
        `;
    } catch (e) {
        container.innerHTML = `<div class="empty-state" style="color:#ff3333"><div>${esc(e.message)}</div></div>`;
    }
}

function downloadDossierMarkdown() {
    if (!latestDossierMarkdown) return;
    const blob = new Blob([latestDossierMarkdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = latestDossierFilename;
    a.click();
    URL.revokeObjectURL(url);
}

// ─────────────────────────────────────────────────────────────────────────────
// Enterprise SaaS: Workspace Plan, Quota & B2B API Key Manager
// ─────────────────────────────────────────────────────────────────────────────

async function loadSaasWorkspace() {
    const usageCard = document.getElementById('saas-usage-card');
    const keysList = document.getElementById('saas-keys-list');
    if (!token) {
        if (usageCard) usageCard.innerHTML = '<div class="card-title">ACTIVE PLAN TELEMETRY</div><div class="card-body"><div class="empty-desc">Login to manage your SaaS tier and API keys.</div></div>';
        return;
    }
    try {
        const [usageRes, keysRes] = await Promise.all([
            fetch(`${API_BASE}/auth/usage`, { headers: { 'Authorization': `Bearer ${token}` } }),
            fetch(`${API_BASE}/auth/api-keys`, { headers: { 'Authorization': `Bearer ${token}` } }),
        ]);
        if (usageRes.ok && usageCard) {
            const u = await usageRes.json();
            document.getElementById('saas-tier-select').value = u.tier || 'pro';
            document.getElementById('saas-org-input').value = u.organization || '';
            usageCard.innerHTML = `
                <div class="card-title">WORKSPACE: ${esc(String(u.organization || u.username).toUpperCase())}</div>
                <div class="card-body">
                    <div class="detail-row"><span class="detail-key">PLAN TIER</span><span class="detail-val accent-text">${esc(String(u.tier).toUpperCase())}</span></div>
                    <div class="detail-row"><span class="detail-key">DAILY QUOTA</span><span class="detail-val">${u.daily_used} / ${u.daily_limit} (${u.daily_remaining} left)</span></div>
                    <div class="detail-row"><span class="detail-key">RATE LIMIT</span><span class="detail-val">${u.rpm_limit} req / min</span></div>
                    <div class="detail-row"><span class="detail-key">FEATURES</span><span class="detail-val">${esc((u.features || []).join(', '))}</span></div>
                </div>
            `;
        }
        if (keysRes.ok && keysList) {
            const data = await keysRes.json();
            const keys = data.keys || [];
            if (!keys.length) {
                keysList.innerHTML = '<div class="empty-state"><div class="empty-icon">🔑</div><div>NO B2B API KEYS MINTED</div></div>';
            } else {
                keysList.innerHTML = keys.map(k => `
                    <div class="key-row">
                        <div>
                            <b>${esc(k.label)}</b> <code style="color:var(--accent);">${esc(k.key_prefix)}</code>
                            <div style="font-size:0.7rem; color:var(--text-muted);">ID: ${esc(k.key_id)} · ${k.revoked ? '<span style="color:#ff3333">REVOKED</span>' : 'ACTIVE'}</div>
                        </div>
                        ${k.revoked ? '' : `<button class="tech-btn muted-btn" onclick="revokeSaasApiKey('${esc(k.key_id)}')">REVOKE</button>`}
                    </div>
                `).join('');
            }
        }
    } catch (e) {
        console.error('Failed loading SaaS workspace:', e);
    }
}

async function updateSaasTier() {
    if (!token) { showAuthModal(); return; }
    const tier = document.getElementById('saas-tier-select').value;
    const org = document.getElementById('saas-org-input').value.trim() || null;
    try {
        const res = await fetch(`${API_BASE}/auth/tier`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ tier, organization: org }),
        });
        if (res.ok) {
            await loadSaasWorkspace();
            await checkAuthStatus();
        } else {
            const err = await res.json();
            alert(formatApiError(err));
        }
    } catch (e) {
        alert(e.message);
    }
}

async function createSaasApiKey() {
    if (!token) { showAuthModal(); return; }
    const label = document.getElementById('saas-key-label').value.trim() || 'B2B Integration';
    const banner = document.getElementById('saas-new-key-banner');
    try {
        const res = await fetch(`${API_BASE}/auth/api-keys`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` },
            body: JSON.stringify({ label }),
        });
        const data = await res.json();
        if (res.ok) {
            banner.style.display = 'block';
            banner.innerHTML = `✓ NEW API KEY MINTED (SAVE NOW — SHOWN ONCE):<br><code style="user-select:all; color:#00ff66;">${esc(data.api_key)}</code>`;
            await loadSaasWorkspace();
        } else {
            alert(formatApiError(data));
        }
    } catch (e) {
        alert(e.message);
    }
}

async function revokeSaasApiKey(keyId) {
    if (!token) return;
    try {
        const res = await fetch(`${API_BASE}/auth/api-keys/${encodeURIComponent(keyId)}`, {
            method: 'DELETE',
            headers: { 'Authorization': `Bearer ${token}` },
        });
        if (res.ok) await loadSaasWorkspace();
    } catch (e) {
        console.error(e);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Enterprise SaaS: Champion vs Challenger Shadow & Persistent Job Ledger
// ─────────────────────────────────────────────────────────────────────────────

async function loadShadowAndLedger() {
    if (!token) return;
    const shadowBox = document.getElementById('shadow-metrics-box');
    const ledgerBox = document.getElementById('job-ledger-box');
    try {
        const [shadowRes, ledgerRes] = await Promise.all([
            fetch(`${API_BASE}/predictions/shadow/metrics`, { headers: { 'Authorization': `Bearer ${token}` } }),
            fetch(`${API_BASE}/jobs/pipeline/ledger?limit=15`, { headers: { 'Authorization': `Bearer ${token}` } }),
        ]);
        if (shadowRes.ok && shadowBox) {
            const s = await shadowRes.json();
            shadowBox.innerHTML = `
                <div class="card-title">SHADOW DEPLOYMENT (PRODUCTION VS STAGING)</div>
                <div class="card-body">
                    <div class="detail-row"><span class="detail-key">EVALUATED</span><span class="detail-val">${s.total_evaluated}</span></div>
                    <div class="detail-row"><span class="detail-key">AGREEMENT RATE</span><span class="detail-val accent-text">${(Number(s.agreement_rate || 0) * 100).toFixed(1)}%</span></div>
                    <div class="detail-row"><span class="detail-key">AVG JSD / L1</span><span class="detail-val">${s.avg_js_divergence} / ${s.avg_l1_divergence}</span></div>
                    <div class="detail-row"><span class="detail-key">PROMOTION READY</span><span class="detail-val">${s.promotion_ready ? 'YES ✓' : 'NO (GATHERING SAMPLES)'}</span></div>
                </div>
            `;
        }
        if (ledgerRes.ok && ledgerBox) {
            const data = await ledgerRes.json();
            const entries = data.entries || [];
            if (!entries.length) {
                ledgerBox.innerHTML = '<div class="card-title">PERSISTENT DISK JOB LEDGER</div><div class="card-body"><div class="empty-desc">No persisted job runs recorded yet.</div></div>';
            } else {
                ledgerBox.innerHTML = `
                    <div class="card-title">PERSISTENT DISK JOB LEDGER (${entries.length})</div>
                    <div class="card-body">
                        <table class="ledger-table">
                            <thead><tr><th>JOB ID</th><th>STATUS</th><th>DURATION</th></tr></thead>
                            <tbody>
                                ${entries.slice(0, 8).map(e => `<tr><td>${esc(e.job_id)}</td><td>${esc(e.status)}</td><td>${e.duration_s || 0}s</td></tr>`).join('')}
                            </tbody>
                        </table>
                    </div>
                `;
            }
        }
    } catch (e) {
        console.error('Failed loading shadow & job ledger:', e);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tactical Camera Video & Team Network Analysis Client
// ─────────────────────────────────────────────────────────────────────────────

let currentVisionVideoId = null;
let currentVisionJobId = null;
let currentVisionPollTimer = null;
let lastVisionResult = null;
let currentPitchVizMode = 'net_a';
let uploadedVideoFps = 25.0;
const VISION_LEAGUES = ['Premier_League', 'La_Liga', 'Serie_A', 'Bundesliga', 'Ligue_1'];
const visionTeamsCache = {};

async function fetchVisionLeagueTeams(league) {
    if (visionTeamsCache[league]) return visionTeamsCache[league];
    const query = `query GetTeams($league: String!) { leagueTeams(league: $league) }`;
    const data = await graphqlQuery(query, { league });
    const teams = Array.isArray(data?.leagueTeams) ? data.leagueTeams : [];
    if (teams.length > 0) {
        visionTeamsCache[league] = teams;
    }
    return teams;
}

function _populateVisionTeamSelect(selectEl, teams, preferredName) {
    if (!selectEl) return;
    selectEl.innerHTML = '';
    teams.forEach(t => {
        const display = t.replace(/_/g, ' ');
        const opt = document.createElement('option');
        opt.value = display;
        opt.textContent = display;
        selectEl.appendChild(opt);
    });
    if (preferredName && teams.some(t => t.replace(/_/g, ' ') === preferredName)) {
        selectEl.value = preferredName;
    }
}

async function loadVisionTeams(league = 'all') {
    const selA = document.getElementById('vision-team-a');
    const selB = document.getElementById('vision-team-b');
    if (!selA || !selB) return;

    const prevA = selA.value;
    const prevB = selB.value;

    try {
        let rawTeams = [];
        if (league === 'all') {
            const batches = await Promise.all(VISION_LEAGUES.map(lg => fetchVisionLeagueTeams(lg)));
            rawTeams = batches.flat();
        } else {
            rawTeams = await fetchVisionLeagueTeams(league);
        }

        const uniqueSorted = Array.from(new Set(rawTeams.filter(Boolean)))
            .sort((a, b) => a.replace(/_/g, ' ').localeCompare(b.replace(/_/g, ' ')));

        if (!uniqueSorted.length) {
            _populateVisionTeamSelect(selA, ['Team A'], 'Team A');
            _populateVisionTeamSelect(selB, ['Team B'], 'Team B');
            return;
        }

        const cleanNames = uniqueSorted.map(t => t.replace(/_/g, ' '));
        const hasPrevA = prevA && prevA !== 'Team A' && prevA !== 'Loading teams...' && cleanNames.includes(prevA);
        const hasPrevB = prevB && prevB !== 'Team B' && prevB !== 'Loading teams...' && cleanNames.includes(prevB);

        const defaultA = hasPrevA
            ? prevA
            : (cleanNames.includes('Barcelona') ? 'Barcelona' : cleanNames[0]);
        let defaultB = hasPrevB
            ? prevB
            : (cleanNames.includes('Real Madrid') ? 'Real Madrid' : (cleanNames[1] || cleanNames[0]));
        if (defaultB === defaultA && cleanNames.length > 1) {
            defaultB = cleanNames.find(n => n !== defaultA) || defaultA;
        }

        _populateVisionTeamSelect(selA, uniqueSorted, defaultA);
        _populateVisionTeamSelect(selB, uniqueSorted, defaultB);
    } catch (e) {
        console.error('Failed loading Vision team dropdowns:', e);
        _populateVisionTeamSelect(selA, ['Team A'], 'Team A');
        _populateVisionTeamSelect(selB, ['Team B'], 'Team B');
    }
}

function applyVisionSamplingPreset(preset) {
    const strideEl = document.getElementById('vision-stride');
    const maxEl = document.getElementById('vision-max-frames');
    const renderEl = document.getElementById('vision-render-mode');
    if (!strideEl || !maxEl) return;

    const fps = Math.max(12, Math.round(uploadedVideoFps || 25));
    if (preset === 'full_match_tactical') {
        strideEl.value = String(Math.max(1, Math.round(fps / 5)));
        maxEl.value = '0';
        if (renderEl && renderEl.value === 'full') {
            renderEl.value = 'full';
        }
    } else if (preset === 'full_match_fast') {
        strideEl.value = String(Math.max(1, Math.round(fps / 3)));
        maxEl.value = '0';
    } else if (preset === 'clip_hd') {
        strideEl.value = '2';
        maxEl.value = '450';
    }
}

function initTacticalVisionControls() {
    const dropzone = document.getElementById('vision-dropzone');
    const fileInput = document.getElementById('vision-file-input');
    const pickBtn = document.getElementById('vision-pick-btn');
    const analyzeBtn = document.getElementById('vision-analyze-btn');
    const compareBtn = document.getElementById('vision-compare-btn');
    const presetSel = document.getElementById('vision-preset-select');
    const cancelBtn = document.getElementById('vision-cancel-btn');
    const leagueSel = document.getElementById('vision-league-select');
    if (!dropzone || !fileInput) return;

    if (leagueSel) {
        leagueSel.addEventListener('change', (e) => loadVisionTeams(e.target.value));
        loadVisionTeams(leagueSel.value || 'all');
    } else {
        loadVisionTeams('all');
    }

    pickBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            uploadTacticalVideo(e.target.files[0]);
        }
    });

    if (presetSel) {
        presetSel.addEventListener('change', (e) => applyVisionSamplingPreset(e.target.value));
    }
    if (cancelBtn) {
        cancelBtn.addEventListener('click', cancelActiveVisionJob);
    }

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            uploadTacticalVideo(e.dataTransfer.files[0]);
        }
    });

    if (analyzeBtn) analyzeBtn.addEventListener('click', startTacticalVisionAnalysis);
    if (compareBtn) compareBtn.addEventListener('click', compareVisionDetectorsVsCoco);
    resumeLatestVisionJobIfAny();
}

async function cancelActiveVisionJob() {
    if (!currentVisionJobId) return;
    const cancelBtn = document.getElementById('vision-cancel-btn');
    if (cancelBtn) {
        cancelBtn.disabled = true;
        cancelBtn.textContent = 'CANCELLING...';
    }
    try {
        await fetch(`${API_BASE}/vision/jobs/${encodeURIComponent(currentVisionJobId)}/cancel`, {
            method: 'POST',
        });
    } catch (e) {
        console.warn('Cancel request error:', e);
    }
}

async function resumeLatestVisionJobIfAny() {
    if (currentVisionPollTimer) return;
    try {
        const res = await fetch(`${API_BASE}/vision/jobs?limit=5`);
        if (!res.ok) return;
        const data = await res.json();
        const jobs = data.jobs || [];
        if (!jobs.length) return;

        const running = jobs.find(j => j.status === 'RUNNING');
        if (running) {
            const progressBox = document.getElementById('vision-progress-box');
            if (progressBox) progressBox.style.display = 'block';
            pollVisionJob(running.job_id);
            currentVisionPollTimer = setInterval(() => pollVisionJob(running.job_id), 1500);
            return;
        }

        if (!lastVisionResult) {
            const latestDone = jobs.find(j => j.status === 'SUCCESS');
            if (latestDone) {
                await pollVisionJob(latestDone.job_id);
            }
        }
    } catch (e) {
        console.debug('Vision resume check skipped:', e);
    }
}

async function uploadTacticalVideo(file) {
    const metaPill = document.getElementById('vision-upload-meta');
    const titleEl = document.getElementById('vision-drop-title');
    const analyzeBtn = document.getElementById('vision-analyze-btn');
    const compareBtn = document.getElementById('vision-compare-btn');
    const presetSel = document.getElementById('vision-preset-select');

    const totalMb = (file.size / (1024 * 1024)).toFixed(1);
    titleEl.textContent = `UPLOADING: ${file.name} (0%)`;
    metaPill.style.display = 'block';
    metaPill.textContent = `Streaming 0.0 / ${totalMb} MB to FastAPI...`;

    const form = new FormData();
    form.append('file', file);

    try {
        const data = await new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            xhr.open('POST', `${API_BASE}/vision/upload`, true);
            if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
            xhr.upload.onprogress = (ev) => {
                if (ev.lengthComputable) {
                    const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
                    const sentMb = (ev.loaded / (1024 * 1024)).toFixed(1);
                    titleEl.textContent = `UPLOADING: ${file.name} (${pct}%)`;
                    metaPill.textContent = `Streaming ${sentMb} / ${totalMb} MB (${pct}%)...`;
                }
            };
            xhr.onload = () => {
                let parsed = {};
                try { parsed = JSON.parse(xhr.responseText || '{}'); } catch (_) {}
                if (xhr.status >= 200 && xhr.status < 300) {
                    resolve(parsed);
                } else {
                    reject(new Error(formatApiError(parsed, `Upload failed (${xhr.status})`)));
                }
            };
            xhr.onerror = () => reject(new Error('Network error during video upload'));
            xhr.send(form);
        });

        currentVisionVideoId = data.video_id;
        uploadedVideoFps = Number(data.fps) || 25.0;
        const mins = (Number(data.duration_s || 0) / 60.0).toFixed(1);
        titleEl.textContent = `READY: ${data.filename}`;
        metaPill.textContent = `ID: ${data.video_id} | ${data.width}x${data.height} @ ${data.fps} FPS | ${mins} min (${data.frame_count} frames)`;
        if (presetSel && Number(data.duration_s || 0) >= 900) {
            presetSel.value = 'full_match_tactical';
            applyVisionSamplingPreset('full_match_tactical');
        }
        analyzeBtn.disabled = false;
        compareBtn.disabled = false;
    } catch (err) {
        titleEl.textContent = 'UPLOAD FAILED — TRY ANOTHER FILE';
        metaPill.textContent = err.message;
    }
}

async function compareVisionDetectorsVsCoco() {
    if (!currentVisionVideoId) return;
    const container = document.getElementById('vision-results-container');
    container.innerHTML = `
        <div class="empty-state">
            <div class="empty-icon">⚔️</div>
            <div>BENCHMARKING FOOTBALL PRETRAINED MODELS VS MS COCO...</div>
            <div class="empty-desc">Evaluating ball recall, player/GK/referee separation, confidence, and latency on sampled frames.</div>
        </div>
    `;
    try {
        const headers = { 'Content-Type': 'application/json' };
        if (token) headers['Authorization'] = `Bearer ${token}`;
        const res = await fetch(`${API_BASE}/vision/compare-detectors`, {
            method: 'POST',
            headers,
            body: JSON.stringify({
                video_id: currentVisionVideoId,
                sample_frames: 15,
                include_nafie: true,
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(formatApiError(data, 'Detector comparison failed'));
        renderDetectorComparisonCard(data, container);
    } catch (err) {
        container.innerHTML = `<div class="empty-state"><div class="empty-icon">⚠️</div><div>COMPARISON ERROR</div><div class="empty-desc">${esc(err.message)}</div></div>`;
    }
}

function renderDetectorComparisonCard(data, container) {
    const rows = (data.benchmarks || []).map(b => {
        const isWin = b.model_key === data.winner_key;
        return `
            <tr style="${isWin ? 'background:rgba(0,255,102,0.08);' : ''}">
                <td><b>${esc(b.label)}</b> ${isWin ? '<span class="hud-badge">WINNER</span>' : ''}<div style="font-size:0.62rem;color:var(--text-muted);">${esc(b.source)}</div></td>
                <td>${b.loaded ? `${b.ball_detection_rate_pct}%` : 'ERR'}</td>
                <td>${b.loaded ? b.avg_players_per_frame : '-'}</td>
                <td>${b.loaded ? b.referee_gk_separated_count : '-'}</td>
                <td>${b.loaded ? `${b.mean_ball_conf} / ${b.mean_player_conf}` : '-'}</td>
                <td>${b.loaded ? `${b.avg_inference_ms} ms` : esc(b.error || '')}</td>
            </tr>
        `;
    }).join('');

    container.innerHTML = `
        <div class="vision-deck">
            <div class="vision-card">
                <div class="vision-card-title">⚔️ PRETRAINED FOOTBALL DETECTORS VS MS COCO (${data.frames_sampled} FRAMES)</div>
                <div class="empty-desc" style="max-width:none; margin-bottom:12px; color:var(--text-bright);">${esc(data.coco_comparison_summary)}</div>
                <table class="ledger-table">
                    <thead>
                        <tr>
                            <th>MODEL</th>
                            <th>BALL RECALL</th>
                            <th>AVG PLAYERS/F</th>
                            <th>GK+REF SEPARATED</th>
                            <th>CONF (BALL/PLY)</th>
                            <th>LATENCY</th>
                        </tr>
                    </thead>
                    <tbody>${rows}</tbody>
                </table>
            </div>
        </div>
    `;
}

async function startTacticalVisionAnalysis() {
    if (!currentVisionVideoId) return;
    if (currentVisionPollTimer) {
        clearInterval(currentVisionPollTimer);
        currentVisionPollTimer = null;
    }

    const progressBox = document.getElementById('vision-progress-box');
    const stageLbl = document.getElementById('vision-stage-label');
    const pctLbl = document.getElementById('vision-progress-pct');
    const bar = document.getElementById('vision-progress-bar');
    const logsEl = document.getElementById('vision-job-logs');

    progressBox.style.display = 'block';
    stageLbl.textContent = 'LAUNCHING PIPELINE...';
    pctLbl.textContent = '5%';
    bar.style.width = '5%';
    logsEl.textContent = 'Submitting job to FastAPI VisionWorker...';

    const maxRaw = Number(document.getElementById('vision-max-frames').value);
    const endRaw = document.getElementById('vision-end-min')?.value;
    const renderMode = document.getElementById('vision-render-mode')?.value || 'full';

    const teamAStr = (document.getElementById('vision-team-a')?.value || 'Team A').replace(/_/g, ' ').trim() || 'Team A';
    const teamBStr = (document.getElementById('vision-team-b')?.value || 'Team B').replace(/_/g, ' ').trim() || 'Team B';

    const payload = {
        video_id: currentVisionVideoId,
        team_a_name: teamAStr,
        team_b_name: teamBStr,
        detector_model: document.getElementById('vision-detector-select').value,
        sampling_preset: document.getElementById('vision-preset-select')?.value || 'custom',
        frame_stride: Number(document.getElementById('vision-stride').value) || 2,
        max_frames: Number.isFinite(maxRaw) && maxRaw >= 0 ? maxRaw : 300,
        start_minute: Number(document.getElementById('vision-start-min')?.value) || 0.0,
        end_minute: (endRaw !== undefined && String(endRaw).trim() !== '') ? Number(endRaw) : null,
        use_pitch_keypoints: Boolean(document.getElementById('vision-use-keypoints').checked),
        run_slm: Boolean(document.getElementById('vision-run-slm').checked),
        render_mode: renderMode,
        render_video: renderMode !== 'none',
    };

    try {
        const headers = { 'Content-Type': 'application/json' };
        if (token) headers['Authorization'] = `Bearer ${token}`;
        const res = await fetch(`${API_BASE}/vision/analyze`, {
            method: 'POST',
            headers,
            body: JSON.stringify(payload),
        });
        const job = await res.json();
        if (!res.ok) throw new Error(formatApiError(job, 'Failed starting analysis'));

        currentVisionJobId = job.job_id;
        const cancelBtn = document.getElementById('vision-cancel-btn');
        if (cancelBtn) {
            cancelBtn.style.display = 'inline-block';
            cancelBtn.disabled = false;
            cancelBtn.textContent = '⏹ CANCEL RUNNING JOB';
        }
        pollVisionJob(job.job_id);
        currentVisionPollTimer = setInterval(() => pollVisionJob(job.job_id), 1500);
    } catch (err) {
        stageLbl.textContent = 'FAILED TO START';
        logsEl.textContent = err.message;
    }
}

async function pollVisionJob(jobId) {
    currentVisionJobId = jobId;
    const stageLbl = document.getElementById('vision-stage-label');
    const pctLbl = document.getElementById('vision-progress-pct');
    const bar = document.getElementById('vision-progress-bar');
    const logsEl = document.getElementById('vision-job-logs');
    const cancelBtn = document.getElementById('vision-cancel-btn');

    try {
        const res = await fetch(`${API_BASE}/vision/jobs/${encodeURIComponent(jobId)}`);
        if (!res.ok) return;
        const job = await res.json();

        const winInfo = job.total_windows > 1 ? ` · WIN ${job.current_window}/${job.total_windows}` : '';
        const frameInfo = job.total_frames > 0 ? ` [${job.processed_frames}/${job.total_frames}f${winInfo}]` : '';
        const speedInfo = job.fps_throughput > 0 ? ` · ${job.fps_throughput.toFixed(1)} FPS` : '';
        stageLbl.textContent = `STAGE ${job.stage_index}/${job.total_stages}: ${job.stage_name}${frameInfo}${speedInfo}`;
        pctLbl.textContent = `${job.progress_pct}%`;
        bar.style.width = `${job.progress_pct}%`;
        if (cancelBtn) {
            cancelBtn.style.display = (job.status === 'RUNNING' || job.status === 'PENDING') ? 'inline-block' : 'none';
        }
        if (job.logs && job.logs.length) {
            logsEl.textContent = job.logs.slice(-12).join('\n');
            logsEl.scrollTop = logsEl.scrollHeight;
        }

        if (job.status === 'SUCCESS' || job.status === 'FAILED' || job.status === 'CANCELLED') {
            if (currentVisionPollTimer) {
                clearInterval(currentVisionPollTimer);
                currentVisionPollTimer = null;
            }
            if (cancelBtn) cancelBtn.style.display = 'none';
            if (job.status === 'SUCCESS' && job.result) {
                lastVisionResult = job.result;
                renderTacticalVisionResults(job.result);
            } else if (job.status === 'CANCELLED') {
                document.getElementById('vision-results-container').innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon">⏹</div>
                        <div>ANALYSIS CANCELLED</div>
                        <div class="empty-desc">Job ${esc(job.job_id)} stopped cleanly and released GPU resources.</div>
                    </div>
                `;
            } else if (job.status === 'FAILED') {
                document.getElementById('vision-results-container').innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon">❌</div>
                        <div>ANALYSIS FAILED</div>
                        <div class="empty-desc">${esc(job.error || 'Unknown error')}</div>
                    </div>
                `;
            }
        }
    } catch (e) {
        console.error('Vision poll error:', e);
    }
}

function renderTacticalVisionResults(res) {
    const container = document.getElementById('vision-results-container');
    const a = res.team_a;
    const b = res.team_b;
    const sc = res.scene_summary;

    const swHtml = (team, labelColor) => `
        <div class="vision-card">
            <div class="vision-card-title" style="color:${labelColor};">${esc(team.team_name)} — STRENGTHS &amp; WEAKNESSES</div>
            <div style="font-family:var(--font-mono); font-size:0.68rem; color:var(--text-muted); margin-bottom:8px;">
                ATTACK: <b>${esc(team.attack_shape.formation)}</b> (${team.attack_shape.width_m}m W · ${team.attack_shape.depth_m}m D · L/C/R ${team.attack_shape.left_channel_pct}%/${team.attack_shape.center_halfspace_pct}%/${team.attack_shape.right_channel_pct}%)<br>
                DEFENCE: <b>${esc(team.defense_shape.block_type)}</b> (${esc(team.defense_shape.formation)} · Line ${team.defense_shape.defensive_line_height_m}m · Hull ${team.defense_shape.hull_area_m2} m² · DEF-MID ${team.defense_shape.def_mid_gap_m}m)
            </div>
            ${(team.strengths || []).map(s => `
                <div class="sw-item">
                    <div class="sw-item-title">+ ${esc(s.title)}</div>
                    <div class="sw-item-ev">${esc(s.evidence)}</div>
                </div>
            `).join('')}
            ${(team.weaknesses || []).map(w => `
                <div class="sw-item weak">
                    <div class="sw-item-title">! ${esc(w.title)}</div>
                    <div class="sw-item-ev">${esc(w.evidence)}</div>
                </div>
            `).join('')}
        </div>
    `;

    container.innerHTML = `
        <div class="vision-deck">
            <div class="vision-kpi-strip">
                <div class="vision-kpi-card">
                    <div class="vision-kpi-label">POSSESSION SPLIT</div>
                    <div class="vision-kpi-val">${a.possession.possession_pct}% / ${b.possession.possession_pct}%</div>
                    <div class="vision-kpi-sub">${esc(a.team_name)} vs ${esc(b.team_name)}</div>
                </div>
                <div class="vision-kpi-card">
                    <div class="vision-kpi-label">PASSES (COMP / PROG)</div>
                    <div class="vision-kpi-val">${a.passes.completed_passes}/${a.passes.total_passes} · ${b.passes.completed_passes}/${b.passes.total_passes}</div>
                    <div class="vision-kpi-sub">Prog: ${a.passes.progressive_passes} vs ${b.passes.progressive_passes}</div>
                </div>
                <div class="vision-kpi-card">
                    <div class="vision-kpi-label">PLAYMAKER HUBS</div>
                    <div class="vision-kpi-val">${esc(a.network.primary_hub_role)} · ${esc(b.network.primary_hub_role)}</div>
                    <div class="vision-kpi-sub">Density: ${a.network.network_density} / ${b.network.network_density}</div>
                </div>
                <div class="vision-kpi-card">
                    <div class="vision-kpi-label">TACTICAL CAM FRAMES</div>
                    <div class="vision-kpi-val">${sc.tactical_frames} / ${sc.sampled_frames}</div>
                    <div class="vision-kpi-sub">${sc.tactical_clips_count} clip(s) · ${esc(sc.detector_used)}</div>
                </div>
            </div>

            <div class="vision-media-grid">
                <div class="vision-card">
                    <div class="vision-card-title">
                        <span>ANNOTATED TACTICAL CAM FEED (H.264)</span>
                        ${res.annotated_video_url ? `<a href="${res.annotated_video_url}" download="${res.job_id}.mp4" class="citation-chip" style="text-decoration:none;">⬇ DOWNLOAD MP4</a>` : ''}
                    </div>
                    ${res.annotated_video_url
                        ? `<video class="vision-video-player" controls autoplay muted loop playsinline src="${res.annotated_video_url}"></video>`
                        : `<div class="empty-desc">Video rendering disabled for this run.</div>`}
                </div>

                <div class="vision-card">
                    <div class="vision-card-title">
                        <span>INTERACTIVE 2D PITCH &amp; TEAM NETWORK</span>
                        <div class="vision-mode-tabs">
                            <button type="button" class="vision-mode-btn active" data-vmode="net_a">${esc(a.team_name)} NET</button>
                            <button type="button" class="vision-mode-btn" data-vmode="net_b">${esc(b.team_name)} NET</button>
                            <button type="button" class="vision-mode-btn" data-vmode="shape_atk">ATTACK SHAPE</button>
                            <button type="button" class="vision-mode-btn" data-vmode="shape_def">DEFENCE BLOCK</button>
                        </div>
                    </div>
                    <svg id="vision-pitch-svg" class="vision-svg-pitch" viewBox="0 0 525 340"></svg>
                    <div id="vision-svg-caption" style="font-family:var(--font-mono); font-size:0.65rem; color:var(--text-muted); margin-top:6px;"></div>
                </div>
            </div>

            <div class="vision-sw-grid">
                ${swHtml(a, '#00ff66')}
                ${swHtml(b, '#ffaa00')}
            </div>

            ${(res.periods && res.periods.length) ? `
            <div class="vision-card">
                <div class="vision-card-title">
                    <span>⏱ CHRONOLOGICAL TACTICAL TIMELINE (${res.periods.length} WINDOWS · ${(sc.match_duration_analyzed_s / 60).toFixed(1)} MIN)</span>
                    ${sc.halftime_side_swap_detected ? '<span class="hud-badge">HALF-TIME END SWAP NORMALIZED</span>' : ''}
                </div>
                <table class="ledger-table">
                    <thead>
                        <tr>
                            <th>PERIOD</th>
                            <th>HALF</th>
                            <th>POSS (A / B)</th>
                            <th>PASSES (PROG)</th>
                            <th>${esc(a.team_name)} ATK/DEF</th>
                            <th>${esc(b.team_name)} ATK/DEF</th>
                            <th>GAPS (A/B)</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${res.periods.map(p => `
                            <tr>
                                <td><b>${esc(p.period_label)}</b></td>
                                <td>H${p.half}</td>
                                <td>${p.possession_pct_a}% / ${p.possession_pct_b}%</td>
                                <td>${p.passes_completed_a} (${p.progressive_passes_a}) · ${p.passes_completed_b} (${p.progressive_passes_b})</td>
                                <td>${esc(p.atk_formation_a)} / ${esc(p.def_formation_a)}</td>
                                <td>${esc(p.atk_formation_b)} / ${esc(p.def_formation_b)}</td>
                                <td>${p.exposed_gaps_a} / ${p.exposed_gaps_b}</td>
                            </tr>
                        `).join('')}
                    </tbody>
                </table>
            </div>
            ` : ''}

            <div class="vision-card">
                <div class="vision-card-title">
                    <span>🧠 SLM POST-MATCH TACTICAL DOSSIER</span>
                    <span class="citation-chip">PROVIDER: ${esc(res.slm_provider_used)}</span>
                </div>
                <pre class="dossier-pre">${esc(res.slm_tactical_report || 'SLM synthesis disabled.')}</pre>
            </div>
        </div>
    `;

    container.querySelectorAll('.vision-mode-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            container.querySelectorAll('.vision-mode-btn').forEach(x => x.classList.remove('active'));
            btn.classList.add('active');
            currentPitchVizMode = btn.getAttribute('data-vmode');
            drawInteractivePitchSvg(lastVisionResult, currentPitchVizMode);
        });
    });

    currentPitchVizMode = 'net_a';
    drawInteractivePitchSvg(res, 'net_a');
}

function drawInteractivePitchSvg(res, mode) {
    const svg = document.getElementById('vision-pitch-svg');
    const cap = document.getElementById('vision-svg-caption');
    if (!svg || !res) return;

    const sx = (x) => (x / 105.0) * 525.0;
    const sy = (y) => (y / 68.0) * 340.0;

    let inner = `
        <rect x="4" y="4" width="517" height="332" fill="none" stroke="#2d5a3c" stroke-width="1.5"/>
        <line x1="262.5" y1="4" x2="262.5" y2="336" stroke="#2d5a3c" stroke-width="1.2"/>
        <circle cx="262.5" cy="170" r="45.7" fill="none" stroke="#2d5a3c" stroke-width="1.2"/>
        <rect x="4" y="69.2" width="82.5" height="201.6" fill="none" stroke="#2d5a3c" stroke-width="1.2"/>
        <rect x="438.5" y="69.2" width="82.5" height="201.6" fill="none" stroke="#2d5a3c" stroke-width="1.2"/>
    `;

    if (mode === 'net_a' || mode === 'net_b') {
        const team = mode === 'net_a' ? res.team_a : res.team_b;
        const col = mode === 'net_a' ? '#00ff66' : '#ffaa00';
        const nodes = team.network.nodes || [];
        const nodeMap = {};
        nodes.forEach(n => { nodeMap[n.id] = n; });

        (team.network.edges || []).forEach(e => {
            const u = nodeMap[e.source];
            const v = nodeMap[e.target];
            if (!u || !v) return;
            const sw = Math.min(7, 1.2 + e.pass_count * 0.9);
            const eCol = e.progressive_count > 0 ? '#00e5ff' : col;
            inner += `<line x1="${sx(u.x_m)}" y1="${sy(u.y_m)}" x2="${sx(v.x_m)}" y2="${sy(v.y_m)}" stroke="${eCol}" stroke-opacity="0.72" stroke-width="${sw}"/>`;
        });

        nodes.forEach(n => {
            const r = Math.min(16, 6 + (n.touches || 1) * 1.1);
            const isHub = n.role === team.network.primary_hub_role;
            inner += `
                <circle cx="${sx(n.x_m)}" cy="${sy(n.y_m)}" r="${r}" fill="#08090a" stroke="${isHub ? '#ffffff' : col}" stroke-width="${isHub ? 2.6 : 1.8}"/>
                <text x="${sx(n.x_m)}" y="${sy(n.y_m) + 3}" text-anchor="middle" fill="#e2e8f0" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700">${esc(n.role)}</text>
            `;
        });
        if (cap) cap.textContent = `${team.team_name} Passing Network | Hub: ${team.network.primary_hub_role} | Density: ${team.network.network_density} | Cyan edges = progressive passes`;
    } else if (mode === 'shape_atk') {
        const drawTeamShape = (team, col, flip) => {
            const nodes = team.network.nodes || [];
            if (!nodes.length) return;
            const xs = nodes.map(n => n.x_m);
            const ys = nodes.map(n => n.y_m);
            const xMin = Math.min(...xs), xMax = Math.max(...xs);
            const yMin = Math.min(...ys), yMax = Math.max(...ys);
            inner += `<rect x="${sx(xMin)}" y="${sy(yMin)}" width="${Math.max(8, sx(xMax - xMin))}" height="${Math.max(8, sy(yMax - yMin))}" fill="${col}" fill-opacity="0.10" stroke="${col}" stroke-dasharray="4 3" stroke-width="1.5"/>`;
            nodes.forEach(n => {
                inner += `<circle cx="${sx(n.x_m)}" cy="${sy(n.y_m)}" r="6" fill="${col}" fill-opacity="0.85"/><text x="${sx(n.x_m)}" y="${sy(n.y_m) - 8}" text-anchor="middle" fill="${col}" font-family="JetBrains Mono" font-size="8">${esc(n.role)}</text>`;
            });
        };
        drawTeamShape(res.team_a, '#00ff66', false);
        drawTeamShape(res.team_b, '#ffaa00', true);
        if (cap) cap.textContent = `Attack Shapes: ${res.team_a.team_name} ${res.team_a.attack_shape.formation} (${res.team_a.attack_shape.width_m}m W) vs ${res.team_b.team_name} ${res.team_b.attack_shape.formation} (${res.team_b.attack_shape.width_m}m W)`;
    } else {
        const drawDef = (team, col) => {
            const lineX = team.team_id === 1 ? team.defense_shape.defensive_line_height_m : (105.0 - team.defense_shape.defensive_line_height_m);
            inner += `<line x1="${sx(lineX)}" y1="8" x2="${sx(lineX)}" y2="332" stroke="${col}" stroke-width="2" stroke-dasharray="6 3"/>`;
            (team.network.nodes || []).forEach(n => {
                inner += `<circle cx="${sx(n.x_m)}" cy="${sy(n.y_m)}" r="5.5" fill="#08090a" stroke="${col}" stroke-width="2"/>`;
            });
        };
        drawDef(res.team_a, '#00ff66');
        drawDef(res.team_b, '#ffaa00');
        if (cap) cap.textContent = `Defensive Lines: ${res.team_a.team_name} ${res.team_a.defense_shape.block_type} (${res.team_a.defense_shape.exposed_channels_count} gap alerts) | ${res.team_b.team_name} ${res.team_b.defense_shape.block_type} (${res.team_b.defense_shape.exposed_channels_count} gap alerts)`;
    }

    svg.innerHTML = inner;
}
