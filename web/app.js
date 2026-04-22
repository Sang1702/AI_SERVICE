const productsEl = document.getElementById("products");
const triggerInfoEl = document.getElementById("triggerInfo");
const userIdEl = document.getElementById("userId");
const searchInputEl = document.getElementById("searchInput");
const searchBtn = document.getElementById("searchBtn");
const addCartBtn = document.getElementById("addCartBtn");
const refreshBtn = document.getElementById("refreshBtn");
const chatWindowEl = document.getElementById("chatWindow");
const chatInputEl = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const activityListEl = document.getElementById("activityList");

const kpiUsers = document.getElementById("kpiUsers");
const kpiProducts = document.getElementById("kpiProducts");
const kpiInteractions = document.getElementById("kpiInteractions");
const kpiModelBest = document.getElementById("kpiModelBest");

function addActivity(action, detail) {
  const li = document.createElement("li");
  const ts = new Date().toLocaleTimeString();
  li.innerHTML = `<strong>[${ts}] ${action}</strong><br/>${detail}`;
  activityListEl.prepend(li);
}

function formatNumber(n) {
  return new Intl.NumberFormat().format(Number(n || 0));
}

function renderProducts(items) {
  productsEl.innerHTML = "";
  if (!items || items.length === 0) {
    productsEl.innerHTML = "<p>No products available.</p>";
    return;
  }
  for (const item of items) {
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `
      <h3>${item.title}</h3>
      <p class="meta"><strong>ID:</strong> ${item.product_id}</p>
      <p class="meta"><strong>Price:</strong> $${Number(item.price).toFixed(2)}</p>
      <p class="meta"><strong>Relevance score:</strong> ${Number(item.score).toFixed(2)}</p>
    `;
    productsEl.appendChild(div);
  }
}

function appendChat(text, role) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user-msg" : "bot-msg"}`;
  div.textContent = text;
  chatWindowEl.appendChild(div);
  chatWindowEl.scrollTop = chatWindowEl.scrollHeight;
}

async function loadDashboard() {
  const userId = userIdEl.value.trim() || "user_1";
  const res = await fetch(`/api/dashboard?user_id=${encodeURIComponent(userId)}`);
  if (!res.ok) throw new Error("Failed to load dashboard data");
  const data = await res.json();
  kpiUsers.textContent = formatNumber(data.stats.users);
  kpiProducts.textContent = formatNumber(data.stats.products);
  kpiInteractions.textContent = formatNumber(data.stats.interactions);
  kpiModelBest.textContent = `${data.model_best} (${data.selection_metric})`;
  renderProducts(data.default_recommendations);
  triggerInfoEl.textContent = "Trigger: dashboard-default";
  addActivity("Dashboard loaded", `User ${userId} with default recommendations.`);
}

async function loadBySearch() {
  const userId = userIdEl.value.trim();
  const q = searchInputEl.value.trim();
  const url = `/api/products/search?user_id=${encodeURIComponent(userId)}&q=${encodeURIComponent(q)}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error("Search request failed");
  const data = await res.json();
  triggerInfoEl.textContent = `Trigger: ${data.trigger}`;
  renderProducts(data.items);
  addActivity("Search trigger", `Query "${q || "(empty)"}" for ${userId}.`);
}

async function loadByAddToCart() {
  const userId = userIdEl.value.trim();
  const url = `/api/products/recommend?user_id=${encodeURIComponent(userId)}&trigger=add_to_cart`;
  const res = await fetch(url);
  if (!res.ok) throw new Error("Add-to-cart request failed");
  const data = await res.json();
  triggerInfoEl.textContent = `Trigger: ${data.trigger}`;
  renderProducts(data.items);
  addActivity("Add-to-cart trigger", `Recomputed recommendations for ${userId}.`);
}

async function sendChat() {
  const user_id = userIdEl.value.trim();
  const message = chatInputEl.value.trim();
  if (!message) return;
  appendChat(message, "user");
  chatInputEl.value = "";
  addActivity("Chat question", message);

  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id, message }),
  });
  const data = await res.json();
  appendChat(data.answer || "No response", "bot");
}

async function safeRun(fn) {
  try {
    await fn();
  } catch (err) {
    console.error(err);
    addActivity("Error", err.message || "Unexpected error");
    appendChat("System error. Please check API/Neo4j status.", "bot");
  }
}

searchBtn.addEventListener("click", () => safeRun(loadBySearch));
addCartBtn.addEventListener("click", () => safeRun(loadByAddToCart));
refreshBtn.addEventListener("click", () => safeRun(loadDashboard));
sendBtn.addEventListener("click", () => safeRun(sendChat));
chatInputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") safeRun(sendChat);
});

appendChat("Welcome! Ask me about user behavior, products, or recommendations.", "bot");
safeRun(loadDashboard);
