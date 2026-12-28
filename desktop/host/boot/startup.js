// The host calls tell() and offer(); the page answers with addresses the host catches.
const part = (id) => document.getElementById(id);
const chinese = navigator.language.startsWith("zh");
const words = chinese ? {
  title: "已保存的工作已损坏",
  choose: "请选择一个备份继续。备份之后的改动不在其中。损坏的文件会保留，不会删除。",
  failed: "这个备份也无法打开，请选择另一个。损坏的文件会保留，不会删除。",
  none: "没有能打开的备份。所有文件都已保留，没有删除任何内容。",
  copy: "备份", open: "打开这个备份", logs: "打开日志", exit: "退出",
} : {
  title: "Your saved work is damaged",
  choose: "Choose a copy to go on from. Changes made after it are not in it. The damaged files are kept, not deleted.",
  failed: "That copy cannot be opened either. Choose another one. The damaged files are kept, not deleted.",
  none: "None of the copies can be opened. All files are kept; nothing was deleted.",
  copy: "Copy", open: "Open this copy", logs: "Open logs", exit: "Exit",
};

function tell(message, failed) {
  document.documentElement.lang = "en";
  part("title").textContent = "LabViz";
  part("message").textContent = message;
  part("logs").textContent = "Open logs";
  part("exit").textContent = "Exit";
  part("retry").hidden = !failed;
  part("local").hidden = false;
  part("choice").hidden = true;
}

function offer({ copies, failed }) {
  document.documentElement.lang = chinese ? "zh" : "en";
  part("title").textContent = words.title;
  part("message").textContent = !copies.length ? words.none : failed ? words.failed : words.choose;
  part("logs").textContent = words.logs;
  part("exit").textContent = words.exit;
  part("retry").hidden = true;
  part("local").hidden = true;
  part("choice").hidden = !copies.length;
  part("copy").ariaLabel = words.copy;
  part("open").textContent = words.open;
  part("open").disabled = false;
  const date = new Intl.DateTimeFormat(navigator.language, { dateStyle: "full", timeStyle: "short" });
  part("copy").replaceChildren(...copies.map(({ id, createdUtcSeconds }) => new Option(date.format(createdUtcSeconds * 1000), id)));
}

part("choice").addEventListener("submit", (event) => {
  event.preventDefault();
  part("open").disabled = true;
  location.href = `labviz-desktop-action://copy/${part("copy").value}`;
});
