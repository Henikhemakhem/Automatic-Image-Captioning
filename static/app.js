const input = document.getElementById("image-input");
const chooseButton = document.getElementById("choose-button");
const changeButton = document.getElementById("change-button");
const analyzeButton = document.getElementById("analyze-button");
const anotherButton = document.getElementById("another-button");
const dropArea = document.getElementById("drop-area");
const previewArea = document.getElementById("preview-area");
const preview = document.getElementById("image-preview");
const resultPanel = document.getElementById("result-panel");
const loadingState = document.getElementById("loading-state");
const fileName = document.getElementById("file-name");
const fileSize = document.getElementById("file-size");
const errorMessage = document.createElement("p");
let selectedFile = null;
let previewUrl = null;

errorMessage.className = "error-message";
errorMessage.setAttribute("role", "alert");
document.querySelector(".upload-panel").append(errorMessage);

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function clearError() {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}

function reset() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  selectedFile = null;
  input.value = "";
  preview.removeAttribute("src");
  previewArea.hidden = true;
  dropArea.hidden = false;
  resultPanel.hidden = true;
  loadingState.hidden = true;
  analyzeButton.disabled = false;
  clearError();
}

function setFile(file) {
  clearError();
  if (!file) return;
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    showError("Please choose a JPEG, PNG, or WebP image.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError("This image is larger than 10 MB. Choose a smaller file.");
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  dropArea.hidden = true;
  previewArea.hidden = false;
  resultPanel.hidden = true;
}

chooseButton.addEventListener("click", () => input.click());
changeButton.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  setFile(input.files[0]);
  input.value = "";
});
anotherButton.addEventListener("click", reset);

dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropArea.classList.add("is-dragging");
});
dropArea.addEventListener("dragleave", () => dropArea.classList.remove("is-dragging"));
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("is-dragging");
  setFile(event.dataTransfer.files[0]);
});

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  loadingState.hidden = false;
  analyzeButton.disabled = true;
  changeButton.disabled = true;
  try {
    const formData = new FormData();
    formData.append("image", selectedFile);
    const response = await fetch("/api/analyze-image", { method: "POST", body: formData });
    const result = await response.json();
    if (!response.ok || !result.success) {
      throw new Error(result.error || "We couldn’t analyze this image. Please try again.");
    }
    document.getElementById("result-category").textContent = result.classification.category;
    document.getElementById("result-confidence").textContent =
      `${Math.round(result.classification.confidence * 100)}% confidence`;
    document.getElementById("result-caption").textContent = result.caption;
    document.getElementById("processing-note").textContent =
      `Analyzed in ${result.processing_time.toFixed(2)} seconds`;
    resultPanel.hidden = false;
    resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    showError(error.message);
  } finally {
    loadingState.hidden = true;
    analyzeButton.disabled = false;
    changeButton.disabled = false;
  }
});
