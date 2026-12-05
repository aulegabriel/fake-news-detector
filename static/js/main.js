// Basic client-side interaction and validation (Chapter 3, Section 3.6).
// The actual classification always happens in the Python backend.
(function () {
  const form = document.getElementById("news-form");
  if (!form) return;

  const textarea = document.getElementById("news_text");
  const counter = document.getElementById("word-count");
  const errorBox = document.getElementById("client-error");
  const submitBtn = document.getElementById("submit-btn");
  const clearBtn = document.getElementById("clear-btn");
  const minWords = parseInt(textarea.dataset.minWords || "20", 10);

  const countWords = (s) => (s.trim() ? s.trim().split(/\s+/).length : 0);

  function updateCount() {
    const n = countWords(textarea.value);
    counter.textContent = n + (n === 1 ? " word" : " words");
    counter.style.color = n > 0 && n < minWords ? "#c0392b" : "";
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }

  textarea.addEventListener("input", () => {
    errorBox.hidden = true;
    updateCount();
  });

  form.addEventListener("submit", (e) => {
    const n = countWords(textarea.value);
    if (n === 0) {
      e.preventDefault();
      showError("Please enter or paste some news text before submitting.");
      return;
    }
    if (n < minWords) {
      e.preventDefault();
      showError("The text is too short. Please provide at least " + minWords + " words.");
      return;
    }
    submitBtn.disabled = true;
    submitBtn.textContent = "Analysing...";
  });

  clearBtn.addEventListener("click", () => {
    textarea.value = "";
    errorBox.hidden = true;
    updateCount();
    textarea.focus();
  });

  document.querySelectorAll("[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      textarea.value = btn.dataset.example;
      errorBox.hidden = true;
      updateCount();
    });
  });

  updateCount();
})();
