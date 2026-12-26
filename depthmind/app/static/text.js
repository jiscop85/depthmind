"use strict";
const TEXT = {
  en: {
    camera: "Camera", units: "Units", sample: "Sample", sample_none: "None", phone: "Phone", default_cam: "Laptop camera",
    s_board: "Board", s_calibrate: "Calibrate", s_scene: "Photos", s_measure: "Measure", s_live: "Live", s_accuracy: "Accuracy",
    board_title: "Print the board", board_1: "Print it at 100 % (actual size), not “fit to page”.", board_2: "Glue it to something flat and stiff, such as a clipboard or a book.", board_3: "Measure the line below the board. It should be 100 mm. If it is not, enter the real length.",
    board_open: "PDF for A4", board_letter: "PDF for US Letter", line_label: "Real length of the line", save: "Save", board_screen: "No printer? Show the board on another screen and calibrate the phone with it. Measuring needs the printed board.", board_show: "Show it on this screen",
    cal_title: "Calibrate the camera", cal_solve: "Calculate the camera", cal_reset: "Start again",
    cal_count: (n, t) => `${n} of ${t} photos`,
    h_start: "Hold the board in front of the camera. Photos are taken by themselves.", h_board: "The board is not visible. Bring it closer and avoid reflections.", h_still: "Hold still.", h_blur: "Blurred. More light, or hold still.", h_move: "Good. Now move or tilt the board.", h_good: "Taken. Now another position.", h_size: "The size of the photo changed. Hold the phone the same way as before.",
    h_edges: "Now bring the board to the edges that are still grey.", h_tilt: "Now tilt the board as the grey pictures show.", h_ready: "Enough. You can calculate now, or add a few more.",
    verdict_good: "Good calibration.", verdict_usable: "Usable. More tilted photos and the board near the edges will improve it.", verdict_bad: "Not reliable. Start again: flat board, focus locked, stronger tilt.",
    f_views: "Photos used", f_error: "Error", f_focal: "Uncertainty of the focal length", f_fov: "Field of view",
    scene_title: "Photograph the scene", scene_1: "Put the board into the scene, about 1 m away. Nothing may move until you are done.", scene_2: "Take the first photo. Then move the camera sideways by about 7 % of the distance (7 cm for 1 m, 3 inches for 3 feet) and take the next one. Move it, do not just turn it.", scene_3: "Take 3 to 5 photos, to the left and to the right of the first one.",
    shoot: "Take a photo", solve: "Calculate depth", clear: "New scene", ruler_title: "Without the board", ruler_text: "Measure how far the camera moved between photo 1 and photo 2 and enter it here.",
    step_first: (d, s) => `Board at ${d}. Now move about ${s} to the side.`, step_next: c => `${c} from the first photo.`, step_far: "Too far from the first photo.", step_near: "Too close to the first photo. Move further.", step_noboard: "The board was not found in this photo.",
    measure_title: "Measure", v_photo: "Photo", v_depth: "Depth", v_ai: "AI", v_cloud: "3D", measure_hint: "Click one point for its distance from the camera, then a second one for the length between them.",
    truth: "The tape measure says", ai: "Compare with AI from one photo", ply: "Download the 3D points (PLY)", export: "Save this scene as a sample",
    distance: "from the camera", length: "between the points", ai_board: v => `AI with the board: ${v}`, ai_raw: v => `AI alone: ${v}`,
    f_cover: "Measured area", f_photos: "Photos", f_steps: "Camera moved", f_repro: "Fit of the photos", saved: "Saved. See “Accuracy”.", exported: f => `Saved in ${f}. Look at the photos before you publish them.`, export_name: "Short name for this sample",
    live_title: "Live depth", live_text: "One camera and a neural network. Metres are shown after the camera has seen the board; the board corrects the network’s scale.",
    live_side: "Network input (small is fast)", live_start: "Start", live_stop: "Stop", live_metric: "Scale from the board", live_age: s => `Scale from the board, ${s} s ago`, live_rel: "No scale yet. Calibrate, then show the board.", live_first: "The first start downloads the model (95 MB).", f_rate: "Frames per second", f_ms: "Time per frame", f_device: "Runs on",
    acc_title: "Accuracy against the tape measure", acc_text: "Every value that you compared with a tape measure. All methods are compared on the same points.", acc_none: "Nothing yet. Measure something, then enter the value of the tape measure.", csv: "Download CSV", acc_rows: "All values (time, camera, kind, tape measure, photos)", remove: "Remove",
    t_method: "Method", t_n: "Values", t_mean: "Mean error", t_bias: "Bias", t_worst: "Worst", t_inside: p => `${p} % of the values lie within the stated uncertainty.`, stereo_m: "Several photos", ai_board_m: "AI, scale from the board", ai_raw_m: "AI alone",
    working: "Calculating…", no_cam: "The camera cannot be opened. Allow it in the browser and close other programs that use it.", need_cal: "Calibrate this camera first.", need_map: "Take photos and calculate first, or open a sample.", phone_text: "Scan this with the phone. Both must be in the same Wi-Fi. If the page does not open, allow Python in the Windows firewall and switch off any VPN.", phone_live: "Live works with a camera on this computer.",
    p_title: "Phone camera", p_shoot: "Take a photo", p_many: "Choose photos from the gallery", p_cal: "Photograph the board: straight, tilted to all four sides, and near the edges.", p_scene: "Photograph the scene with the board. Then move sideways and take the next one.", p_tips: "Hold the phone sideways, always the same way. Use 1x, no macro, and keep a finger on the picture until the focus is locked.", p_sent: "Sent.", p_wait: "Open “Calibrate” or “Photos” on the computer.", cloud_hint: "Drag to turn, scroll to come closer. The small pyramids are the places where the photos were taken.", p_sending: "Sending…", no_net: "No connection to the computer.",
  },
  fa: {
    camera: "دوربین", units: "واحد", sample: "نمونه", sample_none: "هیچ", phone: "گوشی", default_cam: "دوربین لپ‌تاپ",
    s_board: "صفحه", s_calibrate: "کالیبراسیون", s_scene: "عکس‌ها", s_measure: "اندازه‌گیری", s_live: "زنده", s_accuracy: "دقت",
    board_title: "صفحه را چاپ کن", board_1: "با اندازه‌ی واقعی (۱۰۰٪) چاپ کن، نه «هم‌اندازه‌ی کاغذ».", board_2: "آن را روی چیزی صاف و سفت بچسبان، مثل تخته‌شاسی یا کتاب.", board_3: "خط پایین صفحه را با خط‌کش اندازه بگیر. باید ۱۰۰ میلی‌متر باشد. اگر نبود، اندازه‌ی واقعی را وارد کن.",
    board_open: "فایل چاپ، کاغذ A4", board_letter: "فایل چاپ، کاغذ آمریکایی", line_label: "طول واقعی خط", save: "ذخیره", board_screen: "چاپگر نداری؟ صفحه را روی یک نمایشگر دیگر باز کن و گوشی را با آن کالیبره کن. برای اندازه‌گیری، صفحه‌ی چاپی لازم است.", board_show: "نمایش روی همین صفحه",
    cal_title: "کالیبراسیون دوربین", cal_solve: "محاسبه‌ی دوربین", cal_reset: "شروع دوباره",
    cal_count: (n, t) => `${n} عکس از ${t}`,
    h_start: "صفحه را جلوی دوربین بگیر. عکس‌ها خودکار گرفته می‌شوند.", h_board: "صفحه دیده نمی‌شود. نزدیک‌تر بیاور و مراقب بازتاب نور باش.", h_still: "ثابت نگه دار.", h_blur: "تار است. نور را بیشتر کن یا ثابت نگه دار.", h_move: "خوب است. حالا صفحه را جابه‌جا یا کج کن.", h_good: "گرفته شد. حالا یک حالت دیگر.", h_size: "اندازه‌ی عکس عوض شد. گوشی را مثل قبل نگه دار.",
    h_edges: "حالا صفحه را به لبه‌هایی ببر که هنوز خاکستری‌اند.", h_tilt: "حالا صفحه را مثل شکل‌های خاکستری کج کن.", h_ready: "کافی است. می‌توانی محاسبه کنی یا چند عکس دیگر بگیری.",
    verdict_good: "کالیبراسیون خوب است.", verdict_usable: "قابل استفاده است. عکس‌های کج‌تر و نزدیک لبه‌ها آن را بهتر می‌کند.", verdict_bad: "قابل اعتماد نیست. از نو شروع کن: صفحه‌ی صاف، فوکوس قفل، زاویه‌ی بیشتر.",
    f_views: "عکس‌های استفاده‌شده", f_error: "خطا", f_focal: "عدم قطعیت فاصله‌ی کانونی", f_fov: "زاویه‌ی دید",
    scene_title: "از صحنه عکس بگیر", scene_1: "صفحه را در صحنه بگذار، حدود یک متر جلوتر. تا پایان کار هیچ چیز نباید تکان بخورد.", scene_2: "عکس اول را بگیر. بعد دوربین را به ازای هر متر فاصله حدود ۷ سانتی‌متر به پهلو ببر و عکس بعدی را بگیر. دوربین باید جابه‌جا شود، نه اینکه فقط بچرخد.", scene_3: "۳ تا ۵ عکس بگیر، هم از چپ و هم از راست عکس اول.",
    shoot: "عکس بگیر", solve: "محاسبه‌ی عمق", clear: "صحنه‌ی جدید", ruler_title: "بدون صفحه", ruler_text: "فاصله‌ی جابه‌جایی دوربین بین عکس ۱ و عکس ۲ را اندازه بگیر و اینجا بنویس.",
    step_first: (d, s) => `صفحه در فاصله‌ی ${d} است. حالا حدود ${s} به پهلو برو.`, step_next: c => `${c} با عکس اول فاصله دارد.`, step_far: "از عکس اول خیلی دور است.", step_near: "به عکس اول خیلی نزدیک است. بیشتر جابه‌جا شو.", step_noboard: "صفحه در این عکس پیدا نشد.",
    measure_title: "اندازه‌گیری", v_photo: "عکس", v_depth: "عمق", v_ai: "هوش مصنوعی", v_cloud: "سه‌بعدی", measure_hint: "روی یک نقطه بزن تا فاصله‌اش از دوربین را ببینی. نقطه‌ی دوم، طول بین دو نقطه را نشان می‌دهد.",
    truth: "متر چه عددی نشان می‌دهد؟", ai: "مقایسه با هوش مصنوعی از یک عکس", ply: "دانلود نقاط سه‌بعدی", export: "ذخیره‌ی این صحنه به عنوان نمونه",
    distance: "فاصله از دوربین", length: "طول بین دو نقطه", ai_board: v => `هوش مصنوعی با کمک صفحه: ${v}`, ai_raw: v => `هوش مصنوعی به تنهایی: ${v}`,
    f_cover: "سطح اندازه‌گیری‌شده", f_photos: "تعداد عکس", f_steps: "جابه‌جایی دوربین", f_repro: "هماهنگی عکس‌ها", saved: "ذخیره شد. بخش «دقت» را ببین.", exported: f => `در این پوشه ذخیره شد: ${f}. قبل از انتشار، عکس‌ها را نگاه کن.`, export_name: "یک نام کوتاه انگلیسی برای این نمونه",
    live_title: "عمق زنده", live_text: "یک دوربین و یک شبکه‌ی عصبی. وقتی دوربین صفحه را ببیند، فاصله‌ها به متر نشان داده می‌شوند، چون صفحه مقیاس شبکه را درست می‌کند.",
    live_side: "اندازه‌ی ورودی شبکه (کوچک یعنی سریع)", live_start: "شروع", live_stop: "توقف", live_metric: "مقیاس از روی صفحه", live_age: s => `مقیاس از روی صفحه، ${s} ثانیه پیش`, live_rel: "هنوز مقیاس ندارد. اول کالیبره کن، بعد صفحه را نشان بده.", live_first: "بار اول، مدل دانلود می‌شود (۹۵ مگابایت).", f_rate: "فریم در ثانیه", f_ms: "زمان هر فریم", f_device: "پردازنده",
    acc_title: "دقت در برابر متر", acc_text: "همه‌ی مقدارهایی که با متر مقایسه کردی. روش‌ها روی نقطه‌های یکسان مقایسه می‌شوند.", acc_none: "هنوز چیزی نیست. چیزی را اندازه بگیر و عدد متر را وارد کن.", csv: "دانلود جدول", acc_rows: "همه‌ی مقدارها (زمان، دوربین، نوع، متر، عکس‌ها)", remove: "حذف",
    t_method: "روش", t_n: "تعداد", t_mean: "میانگین خطا", t_bias: "انحراف ثابت", t_worst: "بدترین", t_inside: p => `${p}٪ از مقدارها در بازه‌ی خطای اعلام‌شده هستند.`, stereo_m: "چند عکس", ai_board_m: "هوش مصنوعی با کمک صفحه", ai_raw_m: "هوش مصنوعی به تنهایی",
    working: "در حال محاسبه…", no_cam: "دوربین باز نمی‌شود. در مرورگر اجازه بده و برنامه‌های دیگری را که از دوربین استفاده می‌کنند ببند.", need_cal: "اول این دوربین را کالیبره کن.", need_map: "اول عکس بگیر و محاسبه کن، یا یک نمونه باز کن.", phone_text: "این کد را با گوشی اسکن کن. هر دو باید به یک وای‌فای وصل باشند. اگر صفحه باز نشد، در فایروال ویندوز به پایتون اجازه بده و فیلترشکن را خاموش کن.", phone_live: "حالت زنده با دوربینی کار می‌کند که به همین کامپیوتر وصل است.",
    p_title: "دوربین گوشی", p_shoot: "عکس بگیر", p_many: "انتخاب عکس‌ها از گالری", p_cal: "از صفحه عکس بگیر: صاف، کج به هر چهار طرف، و نزدیک لبه‌ها.", p_scene: "از صحنه همراه با صفحه عکس بگیر. بعد به پهلو برو و عکس بعدی را بگیر.", p_tips: "گوشی را افقی و همیشه به یک شکل بگیر. بزرگ‌نمایی ۱ برابر، بدون حالت ماکرو. انگشتت را روی تصویر نگه دار تا فوکوس قفل شود.", p_sent: "فرستاده شد.", p_wait: "روی کامپیوتر بخش «کالیبراسیون» یا «عکس‌ها» را باز کن.", cloud_hint: "برای چرخاندن بکش و برای نزدیک شدن اسکرول کن. هرم‌های کوچک جای دوربین در هر عکس هستند.", p_sending: "در حال فرستادن…", no_net: "ارتباط با کامپیوتر قطع است.",
  },
};
let LANG = "en";
try { LANG = localStorage.getItem("lang") === "fa" ? "fa" : "en"; } catch { /* private mode */ }
const T = (k, ...a) => { const v = TEXT[LANG][k] ?? TEXT.en[k] ?? k; return typeof v === "function" ? v(...a) : v; };
function translate() {
  document.documentElement.lang = LANG; document.documentElement.dir = LANG === "fa" ? "rtl" : "ltr";
  for (const e of document.querySelectorAll("[data-t]")) e.textContent = T(e.dataset.t);
  const b = document.getElementById("lang"); if (b) { b.textContent = LANG === "fa" ? "English" : "فارسی"; b.lang = LANG === "fa" ? "en" : "fa"; }
}
