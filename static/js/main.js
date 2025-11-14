// static/js/main.js
document.addEventListener("DOMContentLoaded", function () {
  const fileInput = document.getElementById("image_file");
  const preview = document.getElementById("preview");
  const urlInput = document.getElementById("image_url");

  fileInput && fileInput.addEventListener("change", function (e) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function (ev) {
      preview.innerHTML = '<img src="' + ev.target.result + '" alt="preview" />';
      urlInput.value = ""; // clear url if file chosen
    };
    reader.readAsDataURL(file);
  });

  urlInput && urlInput.addEventListener("input", function () {
    const val = urlInput.value.trim();
    preview.innerHTML = "";
    if (val) {
      preview.innerHTML = '<img src="' + val + '" alt="preview" onerror="this.style.display=\'none\'" />';
      fileInput.value = "";
    }
  });
});
