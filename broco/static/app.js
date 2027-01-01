"use strict";

const elements = {
  login: document.getElementById("login"),
  loginForm: document.getElementById("login-form"),
  tokenInput: document.getElementById("token-input"),
  loginError: document.getElementById("login-error"),
  app: document.getElementById("app"),
  sidebar: document.getElementById("sidebar"),
  toggleSidebar: document.getElementById("toggle-sidebar"),
  newChat: document.getElementById("new-chat"),
  logout: document.getElementById("logout"),
  tierSelect: document.getElementById("tier-select"),
  conversationList: document.getElementById("conversation-list"),
  chatTitle: document.getElementById("chat-title"),
  messages: document.getElementById("messages"),
  chatForm: document.getElementById("chat-form"),
  promptInput: document.getElementById("prompt-input"),
  sendButton: document.getElementById("send-button"),
  chatError: document.getElementById("chat-error"),
};

const state = {
  conversationId: null,
  sending: false,
  authRequired: false,
};

function scrollToBottom() {
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

function showLogin() {
  elements.app.classList.add("hidden");
  elements.login.classList.remove("hidden");
  elements.loginError.textContent = "";
  elements.tokenInput.value = "";
  elements.tokenInput.focus();
}

function showApp() {
  elements.login.classList.add("hidden");
  elements.app.classList.remove("hidden");
  elements.logout.classList.toggle("hidden", !state.authRequired);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  if (response.status === 401) {
    showLogin();
    throw new Error("Authentication required");
  }
  return response;
}

async function loadTiers() {
  const response = await api("/api/tiers");
  if (!response.ok) return;
  const tiers = await response.json();
  elements.tierSelect.innerHTML = "";
  const auto = document.createElement("option");
  auto.value = "auto";
  auto.textContent = "Auto (route)";
  elements.tierSelect.appendChild(auto);
  for (const tier of tiers) {
    const option = document.createElement("option");
    option.value = tier.name;
    const suffix = tier.enabled ? "" : " (auto disabled)";
    option.textContent = `${tier.name} — ${tier.model}${suffix}`;
    elements.tierSelect.appendChild(option);
  }
}

async function loadConversations() {
  const response = await api("/api/conversations");
  if (!response.ok) return;
  const conversations = await response.json();
  elements.conversationList.innerHTML = "";
  for (const conversation of conversations) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "conversation-item";
    if (conversation.id === state.conversationId) {
      button.classList.add("active");
    }
    button.textContent = conversation.title || `Conversation ${conversation.id}`;
    button.addEventListener("click", () => {
      openConversation(conversation.id).catch(showError);
    });
    elements.conversationList.appendChild(button);
  }
}

function addMessage(role, content) {
  const wrapper = document.createElement("article");
  wrapper.className = `message ${role}`;
  const contentElement = document.createElement("div");
  contentElement.className = "message-content";
  contentElement.textContent = content;
  wrapper.appendChild(contentElement);
  elements.messages.appendChild(wrapper);
  scrollToBottom();
  return wrapper;
}

function addToolBadge(meta, toolCall) {
  const badge = document.createElement("span");
  badge.className = `tool-badge ${toolCall.status === "error" ? "error" : ""}`;
  badge.textContent = `${toolCall.tool_name}: ${toolCall.status}`;
  meta.appendChild(badge);
}

function renderHistory(messages) {
  elements.messages.innerHTML = "";
  for (const message of messages) {
    const element = addMessage(message.role, message.content);
    if (message.role === "assistant") {
      const meta = document.createElement("div");
      meta.className = "message-meta";
      const parts = [];
      if (message.routing && message.routing.tier) parts.push(message.routing.tier);
      if (message.model) parts.push(message.model);
      if (parts.length) {
        const span = document.createElement("span");
        span.textContent = parts.join(" · ");
        meta.appendChild(span);
      }
      for (const toolCall of message.tool_calls || []) {
        addToolBadge(meta, toolCall);
      }
      if (meta.childElementCount > 0) element.appendChild(meta);
    }
  }
  scrollToBottom();
}

async function openConversation(conversationId) {
  if (state.sending) return;
  const response = await api(`/api/conversations/${conversationId}`);
  if (!response.ok) {
    throw new Error(`Could not load conversation (${response.status})`);
  }
  const detail = await response.json();
  state.conversationId = detail.conversation.id;
  elements.chatTitle.textContent =
    detail.conversation.title || `Conversation ${detail.conversation.id}`;
  renderHistory(detail.messages);
  await loadConversations();
  elements.sidebar.classList.remove("open");
}

function resetConversation() {
  if (state.sending) return;
  state.conversationId = null;
  elements.chatTitle.textContent = "New conversation";
  elements.messages.innerHTML = "";
  elements.chatError.textContent = "";
  elements.sidebar.classList.remove("open");
  elements.promptInput.focus();
}

function showError(error) {
  elements.chatError.textContent = error.message || String(error);
}

async function readSse(response, handlers) {
  if (!response.body) {
    throw new Error("Streaming is not supported by this browser");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let eventName = "message";
      const dataLines = [];
      for (const line of rawEvent.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        const data = JSON.parse(dataLines.join("\n"));
        if (handlers[eventName]) handlers[eventName](data);
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
}

async function sendPrompt(event) {
  event.preventDefault();
  if (state.sending) return;
  const prompt = elements.promptInput.value.trim();
  if (!prompt) return;

  state.sending = true;
  elements.sendButton.disabled = true;
  elements.chatError.textContent = "";
  elements.promptInput.value = "";

  addMessage("user", prompt);
  const assistantElement = addMessage("assistant", "");
  const assistantContent = assistantElement.querySelector(".message-content");
  let meta = null;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        conversation_id: state.conversationId,
        tier: elements.tierSelect.value,
      }),
    });
    if (response.status === 401) {
      showLogin();
      throw new Error("Authentication required");
    }
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `Request failed (${response.status})`);
    }

    await readSse(response, {
      delta: (data) => {
        assistantContent.textContent += data.text;
        scrollToBottom();
      },
      done: (data) => {
        state.conversationId = data.conversation_id;
        if (!meta) {
          meta = document.createElement("div");
          meta.className = "message-meta";
          assistantElement.appendChild(meta);
        }
        const info = document.createElement("span");
        info.textContent = data.mood
          ? `${data.tier} · ${data.model} · mood: ${data.mood}`
          : `${data.tier} · ${data.model}`;
        meta.appendChild(info);
        for (const toolCall of data.tool_calls || []) {
          addToolBadge(meta, toolCall);
        }
        if (elements.chatTitle.textContent === "New conversation") {
          elements.chatTitle.textContent =
            prompt.length > 60 ? prompt.slice(0, 60) : prompt;
        }
        loadConversations().catch(() => {});
      },
      error: (data) => {
        throw new Error(data.error || "Stream error");
      },
    });
  } catch (error) {
    showError(error);
    if (!assistantContent.textContent) {
      assistantElement.remove();
    }
  } finally {
    state.sending = false;
    elements.sendButton.disabled = false;
    elements.promptInput.focus();
  }
}

async function login(event) {
  event.preventDefault();
  elements.loginError.textContent = "";
  const response = await fetch("/api/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: elements.tokenInput.value }),
  });
  if (!response.ok) {
    elements.loginError.textContent = "Invalid token";
    return;
  }
  showApp();
  await Promise.all([loadTiers(), loadConversations()]);
}

async function logout() {
  await fetch("/api/logout", { method: "POST", credentials: "same-origin" });
  state.conversationId = null;
  elements.messages.innerHTML = "";
  elements.conversationList.innerHTML = "";
  showLogin();
}

async function init() {
  elements.loginForm.addEventListener("submit", (event) => {
    login(event).catch(showError);
  });
  elements.chatForm.addEventListener("submit", (event) => {
    sendPrompt(event).catch(showError);
  });
  elements.promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      elements.chatForm.requestSubmit();
    }
  });
  elements.newChat.addEventListener("click", resetConversation);
  elements.logout.addEventListener("click", () => {
    logout().catch(showError);
  });
  elements.toggleSidebar.addEventListener("click", () => {
    elements.sidebar.classList.toggle("open");
  });

  try {
    const response = await fetch("/api/auth", { credentials: "same-origin" });
    const auth = await response.json();
    state.authRequired = Boolean(auth.auth_required);
    if (auth.auth_required && !auth.authenticated) {
      showLogin();
      return;
    }
    showApp();
    await Promise.all([loadTiers(), loadConversations()]);
  } catch (error) {
    showLogin();
    elements.loginError.textContent = "Could not reach the Broco server";
  }
}

init();
