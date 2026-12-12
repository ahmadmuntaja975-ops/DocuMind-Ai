
const $ = id => document.getElementById(id);

const fileInput = $("fileInput");
const uploadZone = $("uploadZone");
const uploadStatus = $("uploadStatus");
const documentList = $("documentList");
const chatMessages = $("chatMessages");
const questionInput = $("questionInput");
const questionForm = $("questionForm");
const sendBtn = $("sendBtn");
const resetBtn = $("resetBtn");
const exportBtn = $("exportBtn");

const initialChat = chatMessages.innerHTML;

let busy = false;
let conversation = [];


function setBusy(value) {
    busy = value;

    fileInput.disabled = value;
    sendBtn.disabled = value;
    resetBtn.disabled = value;
    exportBtn.disabled = value;
}


async function apiRequest(url, options = {}) {

    const response = await fetch(url, options);

    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : "Request failed."
        );
    }

    return data;
}


async function checkHealth() {

    const status = $("serverStatus");

    try {

        const data = await apiRequest("/api/health");

        if (data.models_ready) {

            status.textContent = "● AI Online";
            status.className = "server-status online";

        } else {

            status.textContent = "● Models Not Ready";
            status.className = "server-status offline";

        }

    } catch {

        status.textContent = "● Backend Offline";
        status.className = "server-status offline";

    }
}


async function updateStats() {

    const data = await apiRequest("/api/stats");

    $("documentCount").textContent = data.documents;

    $("chunkCount").textContent = data.chunks;
}


function addDocument(filename, chunks) {

    const item = document.createElement("div");
    item.className = "document-item";

    const title = document.createElement("strong");
    title.textContent = filename;

    const info = document.createElement("small");
    info.textContent = `Indexed · ${chunks} chunks`;

    item.append(title, info);

    documentList.appendChild(item);
}


async function uploadFiles(files) {

    if (busy || !files.length) return;

    setBusy(true);

    let successful = 0;
    let failed = 0;

    try {

        for (const file of files) {

            uploadStatus.textContent =
                `Processing ${file.name}...`;

            const formData = new FormData();

            formData.append("file", file);

            try {

                const result = await apiRequest(
                    "/api/upload",
                    {
                        method: "POST",
                        body: formData
                    }
                );

                addDocument(
                    result.filename,
                    result.chunks
                );

                successful++;

            } catch (error) {

                failed++;

                addMessage(
                    "assistant",
                    `${file.name}: ${error.message}`
                );

            }
        }

        uploadStatus.textContent =
            `${successful} indexed, ${failed} failed.`;

        await updateStats();

    } catch (error) {

        uploadStatus.textContent = error.message;

    } finally {

        setBusy(false);
        fileInput.value = "";

    }
}


fileInput.addEventListener("change", () => {

    uploadFiles(Array.from(fileInput.files));

});


uploadZone.addEventListener("dragover", event => {

    event.preventDefault();

    uploadZone.classList.add("dragging");

});


uploadZone.addEventListener("dragleave", () => {

    uploadZone.classList.remove("dragging");

});


uploadZone.addEventListener("drop", event => {

    event.preventDefault();

    uploadZone.classList.remove("dragging");

    uploadFiles(Array.from(event.dataTransfer.files));

});


function scrollToBottom() {

    chatMessages.scrollTop = chatMessages.scrollHeight;

}


function addMessage(role, content) {

    $("welcome")?.remove();

    const message = document.createElement("div");

    message.className = `message ${role}`;

    const label = document.createElement("div");

    label.className = "message-label";

    label.textContent =
        role === "user" ? "YOU" : "DOCUMIND AI";

    const text = document.createElement("div");

    text.className = "message-content";

    text.textContent = content;

    message.append(label, text);

    chatMessages.appendChild(message);

    scrollToBottom();

    return message;
}


function addCopyButton(message, answer) {

    const button = document.createElement("button");

    button.className = "copy-btn";

    button.textContent = "Copy Answer";

    button.addEventListener("click", async () => {

        try {

            await navigator.clipboard.writeText(answer);

            button.textContent = "Copied";

            setTimeout(() => {

                button.textContent = "Copy Answer";

            }, 1500);

        } catch {

            button.textContent = "Copy unavailable";

        }
    });

    message.appendChild(button);
}


function addCitations(message, citations) {

    if (!citations?.length) return;

    const container = document.createElement("div");

    container.className = "citations";

    const title = document.createElement("h4");

    title.textContent = "Verified Source Locations";

    container.appendChild(title);

    citations.forEach(source => {

        const details = document.createElement("details");

        details.className = "citation";

        const summary = document.createElement("summary");

        const location = source.page
            ? `Page ${source.page}`
            : "Document passage";

        summary.textContent =
            `[${source.id}] ${source.source} — ${location}`;

        const passage = document.createElement("p");

        passage.textContent = source.passage;

        const similarity = document.createElement("p");

        similarity.textContent =
            `Retrieval similarity: ${source.score}`;

        details.append(summary, passage, similarity);

        container.appendChild(details);

    });

    message.appendChild(container);
}


questionForm.addEventListener("submit", async event => {

    event.preventDefault();

    if (busy) return;

    const question = questionInput.value.trim();

    if (!question) return;

    addMessage("user", question);

    questionInput.value = "";

    setBusy(true);

    sendBtn.textContent = "Thinking...";

    $("responseInfo").textContent =
        "Retrieving relevant source passages...";

    const loading = addMessage(
        "assistant",
        "Analyzing your documents..."
    );

    const start = performance.now();

    try {

        const result = await apiRequest(
            "/api/ask",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({ question })
            }
        );

        const elapsed =
            ((performance.now() - start) / 1000).toFixed(2);

        loading.remove();

        const message = addMessage(
            "assistant",
            result.answer
        );

        addCitations(message, result.citations);

        addCopyButton(message, result.answer);

        conversation.push({

            question: question,

            answer: result.answer,

            citations: result.citations,

            response_time_seconds: Number(elapsed),

            timestamp: new Date().toISOString()

        });

        $("responseInfo").textContent =
            `Completed in ${elapsed}s · ` +
            `${result.citations.length} source references`;

    } catch (error) {

        loading.remove();

        addMessage("assistant", error.message);

        $("responseInfo").textContent =
            "Request failed.";

    } finally {

        setBusy(false);

        sendBtn.textContent = "Send →";

        questionInput.focus();

        scrollToBottom();

    }
});


chatMessages.addEventListener("click", event => {

    const button = event.target.closest("[data-question]");

    if (!button || busy) return;

    questionInput.value = button.dataset.question;

    questionInput.focus();

});


resetBtn.addEventListener("click", async () => {

    if (busy) return;

    if (!confirm("Clear the entire workspace?")) return;

    setBusy(true);

    try {

        await apiRequest(
            "/api/reset",
            { method: "POST" }
        );

        conversation = [];

        documentList.replaceChildren();

        chatMessages.innerHTML = initialChat;

        uploadStatus.textContent = "Workspace cleared.";

        $("responseInfo").textContent = "Ready";

        await updateStats();

    } catch (error) {

        uploadStatus.textContent = error.message;

    } finally {

        setBusy(false);

    }
});


exportBtn.addEventListener("click", () => {

    if (!conversation.length) {

        alert("No conversation to export.");

        return;

    }

    const blob = new Blob(

        [JSON.stringify(conversation, null, 2)],

        { type: "application/json" }

    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "documind-conversation.json";

    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

});


checkHealth();

updateStats().catch(() => {

    uploadStatus.textContent = "Backend unavailable.";

});

setInterval(checkHealth, 15000);
