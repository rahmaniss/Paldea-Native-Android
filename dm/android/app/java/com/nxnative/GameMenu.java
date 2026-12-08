// The in-game settings: one panel that slides in from the right over the dimmed game (opened by the touch controls' ☰ button, touch_ui.c; by holding − and + together on
// a controller for 1 s; or by holding − for 3 s, which opens it on the controller buttons: android_main.c front_open_menu). Tabs down its left side, each setting a card with
// its choices as chips and what the chosen one does under them; mods, the graphics driver, the controller buttons and the online room are pages inside the panel. Nothing
// pops up over the game: a setting that applies from the next start says so on its card, other news goes to the panel's status line. Every change is written to env.txt
// (GameSettings); the picture, the touch controls, the controller buttons, rumble and the performance overlay change at once (nativeSetting). Every text goes through T.t
package com.nxnative;

import android.app.Activity;
import android.app.Dialog;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.text.InputType;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

public final class GameMenu {
    private GameMenu() { }
    private static native boolean nativeSetting(String key, String value);
    private static native void nativeEditTouch();
    private static native String nativeLsfgImport(byte[] dll, String dir);
    private static native String nativeFramegenNote();   // android_main.c: "" making pictures (or off), "paused:<fps>", "slow:<ms>", "cost:<fps>", "off"
    // why frame generation makes no pictures right now, for the player; null when it does (or the engine is not running)
    private static String framegenNote(Activity a) {
        String n; try { n = nativeFramegenNote(); } catch (UnsatisfiedLinkError e) { return null; }
        if (n == null || n.isEmpty()) return null;
        if (n.equals("ours")) return t(a, "Lossless Scaling's frame generation can't run on this phone, so the app's own frame generation is used instead (see the log for why).");
        if (n.equals("need60")) return t(a, "Off at 30 fps: frame generation needs the game at a locked 60 fps (Performance → Frame rate: 60).");
        if (n.startsWith("paused:")) return t(a, "Paused: the game runs at %s fps here, under its own frame rate. Frame generation comes back on by itself once the game holds it again.", n.substring(7));
        if (n.startsWith("cost:")) return t(a, "Off: even at its lightest it cost the game its own frames here (down to %s fps). Switch it off and on to try again.", n.substring(5));
        if (n.startsWith("slow:")) return t(a, "Off: this GPU needs %s ms for each picture, more than the game can spare. Switch it off and on to try again.", n.substring(5));
        return t(a, "Off until the next start (see the log for why).");
    }   // lsfg_import.cpp: null when done, else why not

    // ---------- look ----------
    private static final int BG = 0xF0121419, CARD = 0xFF1C1F26, CARD_LINE = 0xFF2A2E37, TEXT = 0xFFF2F3F5, SUB = 0xFF9AA0AB, CHIP = 0xFF262A33, WARN = 0xFFFFB74D;
    private static int accent(Activity a) {   // the game's colour: Sword blue, Shield magenta, Violet purple, Scarlet red, Legends: Arceus gold
        String id = GameSettings.game(a)[0].toUpperCase(java.util.Locale.ROOT);
        return id.startsWith("0100ABF") ? 0xFF2E9BFF : id.startsWith("01008DB") ? 0xFFE0306E : id.startsWith("01008F6") ? 0xFF9B5CFF : id.startsWith("0100A3D") ? 0xFFFF4D3D : id.startsWith("01001F5") ? 0xFFD9B45A : 0xFF3DDC97;
    }
    private static int dp(Activity a, float v) { return Math.round(v * a.getResources().getDisplayMetrics().density); }
    private static GradientDrawable round(int color, float r, int stroke, int strokeColor) {
        GradientDrawable g = new GradientDrawable(); g.setColor(color); g.setCornerRadius(r); if (stroke > 0) g.setStroke(stroke, strokeColor); return g;
    }
    private static TextView text(Activity a, String s, float sp, int color, boolean bold) {
        TextView t = new TextView(a); t.setText(s); t.setTextSize(sp); t.setTextColor(color); if (bold) t.setTypeface(Typeface.DEFAULT_BOLD); return t;
    }
    private static String t(Activity a, String en, Object... args) { return T.t(a, en, args); }

    // ---------- the panel ----------
    private static Dialog dlg; private static Activity act; private static LinearLayout rail, body; private static ScrollView scroll; private static TextView status;
    private static String page = "display"; private static final Set<String> RESTART = new HashSet<>();   // settings changed that apply from the next start
    private static final String[][] TABS = { { "display", "Display" }, { "perf", "Performance" }, { "controls", "Controls" }, { "mods", "Mods" }, { "saves", "Saves" },
                                             { "online", "Online" }, { "system", "System" }, { "about", "About" } };

    // android_main.c: what 0 = the menu, 1 = the controller buttons
    public static void show(Activity a, int what) { a.runOnUiThread(() -> open(a, what == 1 ? "remap" : null)); }

    private static void open(Activity a, String start) {
        if (dlg != null && dlg.isShowing()) { if (start != null) go(start); return; }
        act = a; if (start != null) page = start; else if (page.equals("remap") || page.equals("driver") || page.equals("order")) page = "display";
        Dialog d = new Dialog(a); d.requestWindowFeature(Window.FEATURE_NO_TITLE);
        int sw = a.getResources().getDisplayMetrics().widthPixels, sh = a.getResources().getDisplayMetrics().heightPixels;
        LinearLayout panel = new LinearLayout(a); panel.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable pbg = new GradientDrawable(); pbg.setColor(BG); pbg.setCornerRadii(new float[] { dp(a, 22), dp(a, 22), 0, 0, 0, 0, dp(a, 22), dp(a, 22) }); panel.setBackground(pbg);
        // header: the game, a close button
        LinearLayout head = new LinearLayout(a); head.setGravity(Gravity.CENTER_VERTICAL); head.setPadding(dp(a, 20), dp(a, 14), dp(a, 12), dp(a, 8));
        View dot = new View(a); dot.setBackground(round(accent(a), dp(a, 6), 0, 0)); head.addView(dot, new LinearLayout.LayoutParams(dp(a, 10), dp(a, 10)));
        TextView title = text(a, GameSettings.game(a)[1], 19, TEXT, true); title.setPadding(dp(a, 10), 0, 0, 0); head.addView(title, new LinearLayout.LayoutParams(0, -2, 1));
        TextView close = text(a, "✕", 20, SUB, false); close.setPadding(dp(a, 14), dp(a, 6), dp(a, 14), dp(a, 6)); close.setOnClickListener(v -> d.dismiss()); head.addView(close);
        panel.addView(head);
        LinearLayout mid = new LinearLayout(a); mid.setOrientation(LinearLayout.HORIZONTAL);
        rail = new LinearLayout(a); rail.setOrientation(LinearLayout.VERTICAL); rail.setPadding(dp(a, 10), dp(a, 4), dp(a, 6), dp(a, 10));
        ScrollView rs = new ScrollView(a); rs.addView(rail); mid.addView(rs, new LinearLayout.LayoutParams(dp(a, 150), -1));
        scroll = new ScrollView(a); body = new LinearLayout(a); body.setOrientation(LinearLayout.VERTICAL); body.setPadding(dp(a, 8), dp(a, 4), dp(a, 18), dp(a, 18));
        scroll.addView(body); mid.addView(scroll, new LinearLayout.LayoutParams(0, -1, 1));
        panel.addView(mid, new LinearLayout.LayoutParams(-1, 0, 1));
        status = text(a, "", 13, SUB, false); status.setPadding(dp(a, 20), dp(a, 6), dp(a, 20), dp(a, 12)); status.setVisibility(View.GONE); panel.addView(status);
        d.setContentView(panel);
        Window w = d.getWindow();
        w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        w.setLayout(Math.min(sw, Math.max(dp(a, 560), (int) (sw * 0.6f))), sh); w.setGravity(Gravity.END | Gravity.FILL_VERTICAL);
        w.addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND); w.setDimAmount(0.45f);
        w.setWindowAnimations(android.R.style.Animation_InputMethod);   // (slides in from the edge)
        hideBars(w);
        d.setOnKeyListener((x, kc, e) -> remapKey(kc, e));
        d.setOnDismissListener(x -> { dlg = null; RESTART.clear(); capture = null; });
        dlg = d; d.show(); hideBars(w);
        go(page);
    }
    @SuppressWarnings("deprecation")
    private static void hideBars(Window w) {   // the game stays full screen behind the panel (Immersive.java's flags on the panel's own window)
        w.getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_FULLSCREEN
            | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
    }
    private static void say(String s) {   // the status line (in place of toasts over the game)
        if (status == null) return;
        status.setText(s); status.setVisibility(s.isEmpty() ? View.GONE : View.VISIBLE);
    }
    private static void go(String p) {
        page = p; Activity a = act; if (a == null || body == null) return;
        rail.removeAllViews();
        String top = p.equals("remap") ? "controls" : p.equals("driver") ? "system" : p.equals("order") ? "mods" : p;
        for (String[] tb : TABS) {
            boolean on = tb[0].equals(top);
            TextView r = text(a, t(a, tb[1]), 15, on ? TEXT : SUB, on); r.setPadding(dp(a, 14), dp(a, 11), dp(a, 10), dp(a, 11));
            r.setBackground(on ? round((accent(a) & 0x00FFFFFF) | 0x38000000, dp(a, 12), 0, 0) : null);
            r.setOnClickListener(v -> { say(""); capture = null; go(tb[0]); });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.bottomMargin = dp(a, 4); rail.addView(r, lp);
        }
        body.removeAllViews();
        switch (p) {
            case "display": display(a); break;
            case "perf": perf(a); break;
            case "controls": controls(a); break;
            case "remap": remap(a); break;
            case "mods": mods(a); break;
            case "order": order(a); break;
            case "saves": saves(a); break;
            case "online": online(a); break;
            case "driver": driver(a); break;
            case "about": about(a); break;
            default: system(a);
        }
    }
    private static void redraw() { int y = scroll.getScrollY(); go(page); scroll.post(() -> scroll.scrollTo(0, y)); }   // (the same page, kept where it was scrolled)

    // ---------- building blocks ----------
    private static void heading(Activity a, String s) {
        TextView h = text(a, s, 13, SUB, true); h.setAllCaps(true); h.setLetterSpacing(0.08f); h.setPadding(dp(a, 6), dp(a, 14), 0, dp(a, 6)); body.addView(h);
    }
    private static LinearLayout card(Activity a) {
        LinearLayout c = new LinearLayout(a); c.setOrientation(LinearLayout.VERTICAL); c.setBackground(round(CARD, dp(a, 16), 1, CARD_LINE)); c.setPadding(dp(a, 16), dp(a, 12), dp(a, 16), dp(a, 14));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.bottomMargin = dp(a, 10); body.addView(c, lp); return c;
    }
    private static LinearLayout titleRow(Activity a, LinearLayout c, String title, String tag) {
        LinearLayout r = new LinearLayout(a); r.setGravity(Gravity.CENTER_VERTICAL);
        r.addView(text(a, title, 16, TEXT, true), new LinearLayout.LayoutParams(0, -2, 1));
        if (tag != null) { TextView tg = text(a, tag, 11, accent(a), true); tg.setBackground(round(0, dp(a, 10), dp(a, 1), accent(a))); tg.setPadding(dp(a, 8), dp(a, 2), dp(a, 8), dp(a, 2)); r.addView(tg); }
        c.addView(r); return r;
    }
    private static TextView pill(Activity a, String label, boolean on) {
        TextView p = text(a, label, 13, on ? Color.WHITE : SUB, true); p.setPadding(dp(a, 14), dp(a, 5), dp(a, 14), dp(a, 5));
        p.setBackground(on ? round(accent(a), dp(a, 14), 0, 0) : round(CHIP, dp(a, 14), 1, CARD_LINE)); return p;
    }
    // a choice: { value, chip label, what it does }; the chosen one's line under the chips. Applied at once when the engine can (nativeSetting), else tagged "Applies next start"
    private static void choice(Activity a, String key, String title, String[][] opts) {
        LinearLayout c = card(a); String cur = GameSettings.get(a, key);
        titleRow(a, c, title, RESTART.contains(key) ? t(a, "Applies next start") : null);
        HorizontalScrollView hs = new HorizontalScrollView(a); hs.setHorizontalScrollBarEnabled(false);
        LinearLayout chips = new LinearLayout(a); chips.setPadding(0, dp(a, 10), 0, dp(a, 6)); hs.addView(chips); c.addView(hs);
        TextView desc = text(a, "", 13, SUB, false); c.addView(desc);
        boolean found = false; for (String[] o : opts) if (o[0].equals(cur)) found = true;
        for (String[] o : opts) {
            boolean on = o[0].equals(cur) || (!found && o == opts[0]);
            TextView ch = text(a, o[1], 14, on ? Color.WHITE : TEXT, on); ch.setPadding(dp(a, 16), dp(a, 8), dp(a, 16), dp(a, 8));
            ch.setBackground(on ? round(accent(a), dp(a, 18), 0, 0) : round(CHIP, dp(a, 18), 1, CARD_LINE));
            ch.setOnClickListener(v -> { if (!o[0].equals(GameSettings.get(a, key))) set(a, key, o[0]); redraw(); });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2); lp.rightMargin = dp(a, 8); chips.addView(ch, lp);
            if (on) desc.setText(o.length > 2 ? o[2] : "");
        }
        if (desc.getText().length() == 0) desc.setVisibility(View.GONE);
    }
    private static void action(Activity a, String title, String sub, Runnable r) {
        LinearLayout c = card(a); LinearLayout row = titleRow(a, c, title, null);
        row.addView(text(a, "›", 22, SUB, false));
        if (sub != null && !sub.isEmpty()) { TextView s = text(a, sub, 13, SUB, false); s.setPadding(0, dp(a, 4), 0, 0); c.addView(s); }
        c.setOnClickListener(v -> r.run());
    }
    private static void slider(Activity a, String title, String key, int min, int max, int def, java.util.function.IntFunction<String> fmt) {
        slider(a, title, key, min, max, def, fmt, String::valueOf, s -> { try { return Integer.parseInt(s); } catch (NumberFormatException e) { return def; } });
    }
    // a slider whose positions map to the stored values (store) and back (load): the 3D render scale keeps its fractions ("0.80") and Auto ("")
    private static void slider(Activity a, String title, String key, int min, int max, int def, java.util.function.IntFunction<String> fmt,
                               java.util.function.IntFunction<String> store, java.util.function.ToIntFunction<String> load) {
        LinearLayout c = card(a); LinearLayout row = titleRow(a, c, title, null);
        int v = load.applyAsInt(GameSettings.get(a, key));
        v = Math.max(min, Math.min(max, v));
        TextView val = text(a, fmt.apply(v), 14, 0xFFF2F2F5, true); row.addView(val);
        SeekBar sb = new SeekBar(a); sb.setMax(max - min); sb.setProgress(v - min); sb.setPadding(dp(a, 10), dp(a, 14), dp(a, 10), dp(a, 4));
        // neutral, not the game's accent all over (a purple bar and knob on Paldea were too much): a thin rounded grey track, the filled part near-white, a white knob with a soft ring
        android.graphics.drawable.GradientDrawable track = new android.graphics.drawable.GradientDrawable(); track.setColor(0x33FFFFFF); track.setCornerRadius(dp(a, 3)); track.setSize(0, dp(a, 4));
        android.graphics.drawable.GradientDrawable fill = new android.graphics.drawable.GradientDrawable(); fill.setColor(0xFFE6E6EB); fill.setCornerRadius(dp(a, 3)); fill.setSize(0, dp(a, 4));
        android.graphics.drawable.LayerDrawable bar = new android.graphics.drawable.LayerDrawable(new android.graphics.drawable.Drawable[] { track,
            new android.graphics.drawable.ClipDrawable(fill, android.view.Gravity.START, android.graphics.drawable.ClipDrawable.HORIZONTAL) });
        bar.setId(0, android.R.id.background); bar.setId(1, android.R.id.progress);
        bar.setLayerHeight(0, dp(a, 4)); bar.setLayerHeight(1, dp(a, 4)); bar.setLayerGravity(0, android.view.Gravity.CENTER_VERTICAL); bar.setLayerGravity(1, android.view.Gravity.CENTER_VERTICAL);
        sb.setProgressDrawable(bar); sb.setMinHeight(dp(a, 4)); sb.setMaxHeight(dp(a, 4));
        android.graphics.drawable.GradientDrawable knob = new android.graphics.drawable.GradientDrawable(); knob.setShape(android.graphics.drawable.GradientDrawable.OVAL);
        knob.setColor(0xFFFFFFFF); knob.setStroke(dp(a, 3), 0x40FFFFFF); knob.setSize(dp(a, 20), dp(a, 20));
        sb.setThumb(knob); sb.setThumbOffset(dp(a, 10)); sb.setSplitTrack(false); sb.setBackground(null);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar b, int p, boolean user) { val.setText(fmt.apply(p + min)); if (user) set(a, key, store.apply(p + min)); }
            public void onStartTrackingTouch(SeekBar b) { }
            public void onStopTrackingTouch(SeekBar b) { }
        });
        c.addView(sb);
    }
    // a feature locked off for now (android_main.c): its title and why, in place of its choices
    private static void lockedNote(Activity a, String title) {
        LinearLayout c = card(a); titleRow(a, c, title, t(a, "Locked for now"));
        c.addView(text(a, t(a, "Off for every phone until the game holds a solid frame rate without it. It comes back after that."), 13, SUB, false));
    }
    private static void note(Activity a, String s) { TextView n = text(a, s, 13, SUB, false); n.setPadding(dp(a, 6), dp(a, 2), dp(a, 6), dp(a, 10)); body.addView(n); }
    private static TextView button(Activity a, LinearLayout parent, String label, boolean primary, Runnable r) {
        TextView b = text(a, label, 14, primary ? Color.WHITE : TEXT, true); b.setGravity(Gravity.CENTER); b.setPadding(dp(a, 16), dp(a, 9), dp(a, 16), dp(a, 9));
        b.setBackground(primary ? round(accent(a), dp(a, 18), 0, 0) : round(CHIP, dp(a, 18), 1, CARD_LINE)); b.setOnClickListener(v -> r.run());
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2); lp.rightMargin = dp(a, 8); lp.topMargin = dp(a, 8); parent.addView(b, lp); return b;
    }
    private static EditText field(Activity a, LinearLayout parent, String hint) {
        EditText e = new EditText(a); e.setHint(hint); e.setSingleLine(); e.setTextColor(TEXT); e.setHintTextColor(SUB); e.setTextSize(15);
        e.setBackground(round(CHIP, dp(a, 12), 1, CARD_LINE)); e.setPadding(dp(a, 12), dp(a, 10), dp(a, 12), dp(a, 10));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(a, 8); parent.addView(e, lp); return e;
    }

    private static void set(Activity a, String key, String value) {
        String was = GameSettings.get(a, key);
        GameSettings.set(a, key, value);
        // the float-target choices: this menu's "1" is the player's On. An older version's menu wrote "1" for its only choice, which the engine takes out once per
        //   env.txt (android_main.c, mali_white.h mw_env_migrate) unless this marker is there
        if (key.startsWith("DM_VK_B10_")) GameSettings.set(a, "DM_MALI_ENV", "2");
        boolean now;
        if (a instanceof GameActivity && (key.equals("DM_FRAMEGEN") || key.equals("DM_FPS_TARGET"))) ((GameActivity) a).displayMode();
        if (a instanceof GameActivity && key.equals("DM_GYRO")) ((GameActivity) a).gyro();
        if (key.equals("DM_SAVE_SHARED") && value.equals("1") && android.os.Build.VERSION.SDK_INT >= 30 && !android.os.Environment.isExternalStorageManager())   // (save_place needs it)
            try { a.startActivity(new Intent(android.provider.Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, android.net.Uri.parse("package:" + a.getPackageName()))); } catch (Exception e) { }   // (the sensor listened to only while it is on)   // (the screen's rate follows the pictures shown)
        if (key.equals("DM_PERF_OVERLAY")) { if (a instanceof GameActivity) ((GameActivity) a).perfOverlay(value.equals("on")); now = true; }
        else if (key.equals("DM_SUSTAINED")) { if (a instanceof GameActivity) ((GameActivity) a).sustained(); now = true; }
        else if (key.equals("DM_LANG")) now = true;
        else if (key.equals("DM_RUMBLE")) {   // (controller / phone: at once; off and back on: the game's motors, from the next start)
            now = !value.equals("off") && !was.equals("off");
            try { nativeSetting(key, value); } catch (UnsatisfiedLinkError e) { }   // (the touch buttons' click follows Rumble unless set apart: touch_ui.c)
        }
        else { try { now = nativeSetting(key, value); } catch (UnsatisfiedLinkError e) { now = false; } }
        // Widescreen (loader.c wide_patch): the camera is widened as the game loads, to this screen's own aspect (its long side over its short), so from the next
        //   start; to or from it, the picture's box changes at once but the camera only then
        if (key.equals("DM_ASPECT")) {
            if (value.equals("wide")) { android.util.DisplayMetrics dm = new android.util.DisplayMetrics(); a.getWindowManager().getDefaultDisplay().getRealMetrics(dm);
                int l = Math.max(dm.widthPixels, dm.heightPixels), s = Math.min(dm.widthPixels, dm.heightPixels);
                if (s > 0) GameSettings.set(a, "DM_WIDE_RATIO", String.format(java.util.Locale.ROOT, "%.4f", (double) l / s)); }
            if (value.equals("wide") || was.equals("wide")) now = false; }
        if (!now) RESTART.add(key);
    }

    // ---------- the pages ----------
    private static void display(Activity a) {
        heading(a, t(a, "Screen"));
        choice(a, "DM_ASPECT", t(a, "Picture"), new String[][] { { "", "16:9", t(a, "16:9, as the game is made") }, { "fill", t(a, "Fill"), t(a, "Fill the screen (stretched)") },
                                                                    { "20:9", "20:9", t(a, "20:9, for a widescreen mod") },
            { "wide", t(a, "Widescreen"), GameSettings.arceus(a) ? t(a, "Widescreen: the game's camera made as wide as your screen, nothing stretched; the HUD stays 16:9 in the middle") : t(a, "Widescreen: the game's camera made as wide as your screen, nothing stretched (Sword / Shield 1.3.2; the HUD is stretched)") } });
        String rec = GameSettings.profile(a)[6].equals("sgsr") ? "SGSR" : t(a, "Sharp");
        choice(a, "DM_SCALER", t(a, "Upscaling"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: this phone gets %s", rec) },
            { "sharp", t(a, "Sharp"), t(a, "Sharp: the picture upscaled with sharpening (lighter settings keep their detail)") },
            { "sgsr", "SGSR", t(a, "Snapdragon Game Super Resolution (Qualcomm's upscaler)") },
            { "fsr", "FSR", t(a, "AMD FidelityFX Super Resolution 1: edge-aware upscaling, then sharpening (Sharpness sets how much)") }, { "smooth", t(a, "Smooth"), t(a, "Smooth: a plain stretch") } });
        // the picture's colour, graded in the upscaler's last shader (nvn_vk.c color_mode): live
        choice(a, "DM_COLOR", t(a, "Colour"), new String[][] { { "", t(a, "Natural"), t(a, "Natural: the colours as the game draws them") },
            { "vibrant", t(a, "Vibrant"), t(a, "Vibrant: muted colours lifted, a touch more contrast (less grey haze)") }, { "cinematic", t(a, "Cinematic"), t(a, "Cinematic: stronger contrast, a slightly warm tone") } });
        // Frame generation (nvn_vk.c, nvn_fgen.h): off unless the player turns it on, on any GPU; takes effect at once
        //   Lossless Scaling's (nvn_lsfg.h): offered once the player has imported their own Lossless.dll (its shaders, converted, in files/lsfg)
        String[][] fgc = { { "", t(a, "Off"), "" },
            { "on", t(a, "On"), t(a, "On: a picture is made between each two of the game's frames, so 30 fps moves like 60; your input shows a little later") },
            { "lsfg", "Lossless Scaling", t(a, "Lossless Scaling: the in-between picture made by your own copy of Lossless Scaling's frame generation (sharper motion, needs a faster GPU)") } };
        if (!GameSettings.framegenOpen(a)) { lockedNote(a, t(a, "Frame generation (experimental)")); } else {   // (no longer locked: android_main.c)
        choice(a, "DM_FRAMEGEN", t(a, "Frame generation (experimental)"), GameSettings.hasLsfg(a) ? fgc : java.util.Arrays.copyOf(fgc, 2));
        { String fn = framegenNote(a); if (fn != null) note(a, fn); }   // (paused under 25 fps, or cut off for the GPU's time: said here, not only in the log)
        if (GameSettings.hasLsfg(a))   // Lossless Scaling's pictures a game frame (nvn_vk.c lsfg_mult); Auto: as many as the display's rate divides evenly
            choice(a, "DM_LSFG_MULT", t(a, "Lossless Scaling pictures"), new String[][] {
                { "", t(a, "Auto"), t(a, "Auto: as many as the screen's rate allows (a 30 fps game: 4x at 120 Hz, 3x at 90 Hz, 2x at 60 Hz)") },
                { "2", "2x", t(a, "2x: one picture between each two of the game's frames (30 fps moves like 60)") },
                { "3", "3x", t(a, "3x: two pictures between each two frames (like 90 fps; even on a 90 Hz screen only)") },
                { "4", "4x", t(a, "4x: three pictures between each two frames (like 120 fps; needs a 120 Hz screen and a fast GPU)") } });
            choice(a, "DM_LSFG_TARGET", t(a, "Lossless Scaling target rate"), new String[][] {
                { "", t(a, "Fixed"), t(a, "Fixed: the pictures above for every game frame") },
                { "60", "60", t(a, "60 fps: as many pictures as reach 60 frames a second (the screen's refreshes allow)") },
                { "90", "90", t(a, "90 fps: as many pictures as reach 90 frames a second (needs a 90 Hz or faster screen)") },
                { "120", "120", t(a, "120 fps: as many pictures as reach 120 frames a second (needs a 120 Hz screen and a fast GPU)") } });
            choice(a, "DM_LSFG_FLOW", t(a, "Lossless Scaling motion search size"), new String[][] {
                { "25", "25%", t(a, "25%: the lightest, the roughest motion") },
                { "", "50%", t(a, "50%: light (the default)") },
                { "75", "75%", t(a, "75%: better motion, more GPU time") },
                { "100", "100%", t(a, "100%: the frame's own size, the most GPU time") } });
        if (!GameSettings.hasLsfg(a)) {   // (the player's own copy: Lossless Scaling is a paid app, nothing of it comes with this one)
            note(a, t(a, "Own Lossless Scaling? Import its Lossless.dll (in the program's folder) to use its frame generation here."));
            LinearLayout lr = new LinearLayout(a); body.addView(lr);
            button(a, lr, t(a, "Import Lossless.dll"), false, () -> pick(a, Intent.ACTION_OPEN_DOCUMENT, null, REQ_LSFG)); } }
        // HD textures: the player's own retexture mods (Mods), on Auto only on phones with the memory for them (GameSettings.profile, android_main.c mod_root);
        //   offered once such a mod is in the mods folder
        if (GameSettings.hasTexturePack(a)) {
            boolean hdAuto = GameSettings.profile(a)[8].equals("on");
            choice(a, "DM_HD_TEXTURES", t(a, "HD textures"), new String[][] {
                { "", t(a, "Auto"), hdAuto ? t(a, "Auto: on for this phone") : t(a, "Auto: off for this phone (HD texture mods need 12 GB of memory)") },
                { "on", t(a, "On"), t(a, "On: your HD texture mods load (more memory, slower area loads)") },
                { "off", t(a, "Off"), t(a, "Off: the game's own textures (your HD texture mods stay installed)") } });
        }
        heading(a, t(a, "Overlay"));
        choice(a, "DM_PERF_OVERLAY", t(a, "Performance overlay"), new String[][] { { "", t(a, "Off"), "" }, { "on", t(a, "On"), t(a, "On: fps, temperature, GPU, memory, battery") } });
    }
    private static void perf(Activity a) {
        String[] p = GameSettings.profile(a);
        note(a, t(a, "This phone: %s", p[1]));
        heading(a, t(a, "Speed"));
        String g = t(a, p[2].equals("high") ? "High" : p[2].equals("auto") ? "Adaptive" : "Low");
        String[][] gfx = { { "", t(a, "Auto"), t(a, "Auto: this phone gets %s", g) }, { "high", t(a, "High"), t(a, "High: TV mode, 1080p, full effects") },
            { "low", t(a, "Low"), t(a, GameSettings.paldea(a) ? "Low: handheld mode, 720p, lighter" : "Low: 3D at about 600p, lighter") }, { "auto", t(a, "Adaptive"), t(a, "Adaptive: High, a lighter picture while the phone is hot or slow") },
            // Lowest: handheld mode with the game's 3D render scale capped (Pokémon Sword / Shield: the engine's hle_resscale.c; Scarlet / Violet have no such scale)
            { "lowest", t(a, "Lowest"), t(a, GameSettings.paldea(a) ? "Lowest: handheld mode, 3D at 960x540, coolest" : "Lowest: 3D at 960x540, coolest") } };
        choice(a, "DM_GRAPHICS", t(a, "Graphics"), GameSettings.paldea(a) || GameSettings.arceus(a) ? java.util.Arrays.copyOf(gfx, 4) : gfx);   // (Lowest: Sword / Shield's render scale only)
        // Quality (docked) or Performance (handheld), live (android_main.c DM_DISPLAY_MODE); Sword / Shield keep TV mode and draw the 3D at 720p for Performance
        boolean galarMode = GameSettings.isShield(a) || "0100ABF008968000".equalsIgnoreCase(GameSettings.game(a)[0]);
        choice(a, "DM_DISPLAY_MODE", t(a, "Mode"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: as the Graphics setting decides") },
            { "quality", t(a, "Quality"), t(a, "Quality: docked: 1080p and the game's full effects") },
            { "performance", t(a, "Performance"), galarMode ? t(a, "Performance: the 3D at 720p: cooler and steadier (the HUD and text stay sharp)")
                                                             : t(a, "Performance: handheld: 720p and the game's lighter settings: cooler and steadier") } });
        // Sword / Shield: the TV-mode window size (loader.c galar_res_patch), from the next start
        if (galarMode) choice(a, "DM_GALAR_RES", t(a, "Resolution"), new String[][] {
            { "720", "720p", t(a, "720p: lightest, for phones that cannot hold 30 (from the next start)") },
            { "", "1080p", t(a, "1080p, as the game is made") },
            { "1440", "1440p", t(a, "1440p: sharper, but heavier on the GPU (fewer fps, a warmer phone; from the next start)") } });
        // Legends: Arceus's TV-mode render size (loader.c arc_res): 1080p as the game is made, or 1440p (sharper, heavier); from the next start
        // Legends: Arceus: the TV-mode render size (loader.c arc_res; the GPU memory grows with it), from the next start
        if (GameSettings.arceus(a)) choice(a, "DM_ARC_RES", t(a, "Resolution"), new String[][] {
            { "720", "720p", t(a, "720p: lightest, for phones that cannot hold 30 (from the next start)") },
            { "", "1080p", t(a, "1080p, as the game is made") },
            { "1440", "1440p", t(a, "1440p: sharper, but heavier on the GPU (fewer fps, a warmer phone; from the next start)") } });
        // Legends: Arceus: the POTATO mod's draw distance and shadows (android_main.c lowspec, DM_LOWSPEC 1 / 2), for phones that cannot hold its frame rate
        // Legends: Arceus: flat normal maps on the field's ground and tree bark (setup_game.py flat_normals): on this engine their detail lights shadowed ground purple
        if (GameSettings.arceus(a)) choice(a, "DM_FLAT_NORMALS", t(a, "No reflections"), new String[][] { { "", t(a, "On"), t(a, "On: smooth ground lighting, no purple shadows") },
            { "0", t(a, "Off"), t(a, "Off: the ground's full lighting detail (purple shadows in places)") } });
        if (GameSettings.arceus(a)) choice(a, "DM_LOWSPEC", t(a, "Lower specs"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: this phone gets %s", t(a, p[8].isEmpty() ? "Off" : "On")) },
            { "0", t(a, "Off"), t(a, "Off: the world as the game draws it") },
            { "1", t(a, "On"), t(a, "On: shorter draw distance for Pokémon, people and trees, lighter shadows") }, { "2", t(a, "Lowest"), t(a, "Lowest: shorter draw distance and no shadows") } });
        // Legends: Arceus: how far trees, terrain detail and animation reach (android_main.c draw_distance: the player's own config files, changed at start)
        // Legends: Arceus: how far trees, terrain detail, people and Pokémon reach (android_main.c draw_distance: the player's own config files, changed at start)
        if (GameSettings.arceus(a)) slider(a, t(a, "Draw distance"), "DM_DRAW_DIST", 50, 200, 100, v -> v == 100 ? t(a, "the game's own (100 %)") : v + " %");
        // Legends: Arceus: the strong / agile style moves' start effects (android_main.c style_fx, the No More Styles 1.2 mod): off by default, they covered the screen with grey boxes
        if (GameSettings.arceus(a)) choice(a, "DM_ARC_STYLE_FX", t(a, "Style move effects"), new String[][] { { "", t(a, "Off"), t(a, "Off: no full-screen animation as a strong or agile style move starts (it left grey boxes on many phones); the moves work as before") },
            { "1", t(a, "On"), t(a, "On: the game's own animation (grey boxes on some phones)") } });
        // Sword / Shield: shadow maps and the terrain detail layers' draw distance (loader.c galar_shadow_patch / galar_draw_patch), from the next start
        if (galarMode) {
            choice(a, "DM_SHADOWS", t(a, "Shadows"), new String[][] { { "", t(a, "Normal"), t(a, "Normal: as the game is made") },
                { "low", t(a, "Low"), t(a, "Low: softer shadows, lighter on the GPU (from the next start)") },
                { "lowest", t(a, "Lowest"), t(a, "Lowest: soft shadows near you only, far shadows off: the lightest (from the next start)") } });
            slider(a, t(a, "Draw distance"), "DM_DRAW_DIST", 50, 200, 100, v -> v == 100 ? t(a, "the game's own (100 %)") : v + " %");
            note(a, t(a, "How far grass and field details are drawn (from the next start). Lower: lighter and cooler. Higher: more detail in the distance, heavier on the GPU."));
        }
        // the shaders this phone knows, built before the game starts (nvn_vk.c DM_VK_PREWARM): from the next start
        choice(a, "DM_VK_PREWARM", t(a, "Shaders at start"), new String[][] {
            { "", t(a, "All before playing"), t(a, "Every shader this phone has used is built before the game starts, on all cores: a short wait, then nothing missing or stuttering") },
            { "background", t(a, "While playing"), t(a, "The game starts at once and builds them as it goes: objects can be missing or stutter for the first minutes") } });
        // the game's own 3D render scale, capped (android_main.c DM_RES_CAP, hle_resscale.c): Sword / Shield, at once. The HUD and text stay sharp; only the 3D is drawn smaller
        // Battery saver (android_main.c power_saver, #333): live
        if (!GameSettings.arceus(a)) choice(a, "DM_POWER", t(a, "Power"), new String[][] { { "", t(a, "Balanced"), t(a, "Balanced: the best picture this phone holds at a steady frame rate") },
            { "saver", t(a, "Battery saver"), t(a, "Battery saver: a cooler phone and a longer battery: 30 fps on Auto, a lighter picture, and it eases off sooner when the phone warms up") } });
        // a slider (the user, 2026-11-19): the leftmost position Auto, then 35 % (Sword / Shield: budget GPUs such as the Adreno 610 / 613 or Mali-G52; Legends: Arceus
        //   from 50 %, as low as its own setting goes) to 100 % in steps of 5; stored as before ("" Auto, "0.85"), so env.txt and the engine are unchanged
        if (!GameSettings.paldea(a)) {
            final int lo = GameSettings.arceus(a) ? 10 : 7, auto = lo - 1;   // (position v = v * 5 %)
            slider(a, t(a, "3D render scale"), "DM_RES_CAP", auto, 20, auto, v -> v == auto ? t(a, "Auto") : (v * 5) + " %",
                   v -> v == auto ? "" : String.format(java.util.Locale.ROOT, "%.2f", v * 5 / 100.0),
                   st -> { try { double d = Double.parseDouble(st); return Math.max(lo, Math.min(20, (int) Math.round(d * 20))); } catch (RuntimeException e) { return auto; } });
            note(a, GameSettings.arceus(a) ? t(a, "Left: Auto, the game's own resolution. Lower: cooler and faster, the 3D softer; text and menus stay sharp.")
                                           : t(a, "Left: Auto, what the Graphics setting gives, lowered by itself when the phone is hot. Lower: cooler and faster, the 3D softer; text and menus stay sharp."));
        }
        if (GameSettings.has60(a)) choice(a, "DM_FPS_TARGET", t(a, "Frame rate"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: this phone gets %s fps", GameSettings.arceus(a) ? "30" : p[5]) },
            { "30", "30 fps", t(a, "30 fps, as the game is made") }, { "60", "60 fps", GameSettings.paldea(a) ? t(a, "Up to 60 fps: smoother where the phone can, the game keeps its real speed")
                                                                                               : t(a, "60 fps: smoother; drops to 720p when needed to hold 60 (with Graphics on Auto or Adaptive)") },
            { "dyn", t(a, "Dynamic"), t(a, "Dynamic: 60 where the phone can, 30 where it cannot, at the full picture; game speed stays right") } });
        if (GameActivity.sustainedSupported(a)) choice(a, "DM_SUSTAINED", t(a, "Sustained performance"), new String[][] {
            { "", t(a, "Off"), t(a, "Off: the phone's full speed, which drops when it gets hot") }, { "on", t(a, "On"), t(a, "On: a speed the phone can hold for hours, fewer slowdowns when hot") } });
        heading(a, t(a, "Memory"));
        choice(a, "DM_VK_TEX_QUALITY", t(a, "Textures"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: this phone gets %s", t(a, p[3].equals("half") ? "Half" : "Full")) },
            { "full", t(a, "Full"), t(a, "Full: the game's textures as they are") }, { "half", t(a, "Half"), t(a, "Half: large textures at half size, less memory and GPU work") } });
        choice(a, "DM_VK_BC_TRANSCODE", t(a, "Texture format"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: compact on GPUs without BC (Mali, Xclipse, PowerVR), converted once and kept") },
            { "off", t(a, "Full decode"), t(a, "Full decode: more memory, no conversion (Snapdragon is not affected either way)") } });
    }
    private static void controls(Activity a) {
        heading(a, t(a, "Controller"));
        choice(a, "DM_PAD_LAYOUT", t(a, "Controller buttons"), new String[][] { { "", t(a, "By position"), t(a, "By position, as on a Switch pad") },
                                                                                 { "labels", t(a, "By label"), t(a, "By label (the button marked A is A)") } });
        action(a, t(a, "Remap controller buttons"), t(a, "Or hold − for 3 s on a controller. Hold − and + together for 1 s to open this menu."), () -> go("remap"));
        choice(a, "DM_RUMBLE", t(a, "Rumble"), new String[][] { { "", t(a, "On"), t(a, "On: the controller's motor, else the phone's") }, { "pad", t(a, "Controllers only"), "" },
                                                                 { "off", t(a, "Off"), "" } });
        // the right stick / camera, touch and controller alike (hle_hid.c rsens)
        // a slider (the user, 2026-11-20: every % setting is a slider): positions 10..40 = 50 % to 200 % in steps of 5; stored as before ("" = 100 %, else the percent)
        slider(a, t(a, "Camera sensitivity"), "DM_RSTICK_SENS", 10, 40, 20, v -> v == 20 ? t(a, "100 % (as on the Switch)") : (v * 5) + " %",
               v -> v == 20 ? "" : String.valueOf(v * 5),
               st -> { try { return Math.max(10, Math.min(40, Math.round(Integer.parseInt(st.trim()) / 5f))); } catch (RuntimeException e) { return 20; } });
        note(a, t(a, "How fast the right stick and the touch camera turn. Lower: slower and finer. Higher: full speed with less of the stick."));
        if (GameSettings.arceus(a)) {   // (Legends: Arceus's own: the movement stick, the touch camera, the on-screen right stick, gyro aiming; the engine has them for every game)
            // the left stick / movement, touch and controller alike (hle_hid.c lsens): full speed with less of the stick (Arceus-Native-Android#9: running needs a near-full push)
            slider(a, t(a, "Movement stick sensitivity"), "DM_LSTICK_SENS", 100, 200, 100, v -> v + " %");   // (drag: at 150 % full speed and running come with less of the stick)
            // the touch camera (touch_ui.c cam_pct / cam_stick, Arceus-Native-Android #28): its own speed, apart from the right stick's, and how a finger turns it
            slider(a, t(a, "Touch camera sensitivity"), "DM_TOUCH_CAM_SENS", 25, 300, 100, v -> v + " %");
            choice(a, "DM_TOUCH_CAMERA", t(a, "Touch camera"), new String[][] { { "", t(a, "Drag"), t(a, "Drag: the camera follows the finger's movement and stops when it stops") },
                { "stick", t(a, "Stick"), t(a, "Stick: where the finger lands is the centre; hold it away to keep turning, faster the further (hold-to-lock-on is off)") } });
            choice(a, "DM_TOUCH_RSTICK", t(a, "Right stick on screen"), new String[][] { { "", t(a, "Show"), "" }, { "off", t(a, "Hide"), t(a, "Hide: the camera is turned with a finger only") } });
            // gyro aiming (GameActivity.gyro, hle_hid.c): the phone's gyroscope turns the camera, at the camera sensitivity above
            choice(a, "DM_GYRO", t(a, "Gyro aiming"), new String[][] { { "", t(a, "Off"), t(a, "Off: moving the phone does nothing") },
                { "aim", t(a, "While aiming"), t(a, "While aiming (ZL held): turn and tilt the phone to aim") }, { "on", t(a, "Always"), t(a, "Always: turning the phone turns the camera") } });
        }
        heading(a, t(a, "Touch controls"));
        // the sticks (touch_ui.c float_on): fixed where the layout puts them, or floating (the left one comes to the thumb; the right half drags the camera)
        choice(a, "DM_TOUCH_STICKS", t(a, "Sticks"), new String[][] { { "", t(a, "Fixed"), t(a, "Fixed: the sticks stay where they are drawn, as on Joy-Cons") },
            { "floating", t(a, "Floating"), t(a, "Floating: touch anywhere on the left half to move (the stick comes to your thumb); drag on the right half to turn the camera") } });
        // L3 / R3 (pressing the sticks, touch_ui.c): off by default, Sword and Shield hardly use them (the left stick whistles in the Wild Area)
        choice(a, "DM_TOUCH_L3R3", t(a, "L3 / R3 buttons"), new String[][] { { "", t(a, "Off"), t(a, "Off: no L3 / R3 on screen (a controller's stick buttons still work)") },
                                                                             { "on", t(a, "On"), t(a, "On: L3 and R3 above the sticks (move them with Move the touch controls)") } });
        // the short click when a touch button is pressed (touch_ui.c): by default it goes with Rumble, so Rumble Off silences the phone entirely (#114)
        choice(a, "DM_TOUCH_HAPTIC", t(a, "Vibrate on press"), new String[][] { { "", t(a, "Like rumble"), t(a, "Like rumble: off when Rumble is Off") },
                                                                                { "on", t(a, "On"), "" }, { "off", t(a, "Off"), "" } });
        slider(a, t(a, "Opacity"), "DM_TOUCH_OPACITY", 20, 100, 100, v -> v + " %");
        slider(a, t(a, "Button size"), "DM_TOUCH_SIZE", 80, 130, 100, v -> v + " %");
        // the world's touch gestures (touch_ui.c field_gest, Arceus-Native-Android#5): the games with touch menus only
        if (GameSettings.arceus(a)) choice(a, "DM_TOUCH_GESTURES", t(a, "Touch gestures"), new String[][] {
            { "", t(a, "On"), t(a, "On: tap = A, swipe up = throw, left / right = L / R, down = X, taps on the item bubbles") },
            { "off", t(a, "Off"), t(a, "Off: the screen only turns the camera; use the buttons (menus still take taps)") } });   // (touch_ui.c size_k: every control, the moved ones too)
        // Legends: Arceus's own moves on the controls (touch_ui.c edge_run / ride_swipe): the buttons from the game's own help text and HUD guide table
        if (GameSettings.arceus(a)) choice(a, "DM_TOUCH_EDGE_RUN", t(a, "Edge-run"), new String[][] {
            { "", t(a, "On"), t(a, "On: push the stick past its ring to dash") },
            { "off", t(a, "Off"), t(a, "Off: the stick only walks and runs") } });
        if (GameSettings.arceus(a)) choice(a, "DM_TOUCH_RIDE_SWIPE", t(a, "Ride button"), new String[][] {
            { "", t(a, "Tap or swipe"), t(a, "Tap + to call a ride Pokémon, swipe it left / right to change Pokémon") },
            { "off", t(a, "Tap only"), t(a, "+ works as on the console") } });
        slider(a, t(a, "Fade after"), "DM_TOUCH_FADE", 0, 10, 3, v -> v == 0 ? t(a, "never fade") : t(a, "%d s without a touch", v));
        action(a, t(a, "Move the touch controls"), t(a, "Drag a control to move it. To resize one, touch it, then pinch with two fingers anywhere. Double-tap to hide. Hold − for 2 s to save (hold + and − together to reset)."), () -> {
            if (dlg != null) dlg.dismiss(); try { nativeEditTouch(); } catch (UnsatisfiedLinkError e) { } });
    }
    // Remapping (PadMapping.java, DM_PAD_MAPPING): tap a Switch button, then press the controller key for it (the panel takes the key: remapKey)
    private static String capture;
    private static void remap(Activity a) {
        Map<String, Integer> map = PadMapping.parse(GameSettings.get(a, "DM_PAD_MAPPING"));
        heading(a, t(a, "Remap controller buttons"));
        note(a, t(a, "Tap a button, then press the controller key you want for it."));
        for (String[] btn : PadMapping.BUTTONS) {
            LinearLayout c = card(a); LinearLayout row = titleRow(a, c, btn[1], null);
            Integer kc = map.get(btn[0]); boolean wait = btn[0].equals(capture);
            row.addView(text(a, wait ? t(a, "Press a key…") : kc != null ? PadMapping.keyName(kc) : t(a, "default"), 14, wait ? accent(a) : SUB, wait));
            if (wait) c.setBackground(round(CARD, dp(a, 16), dp(a, 2), accent(a)));
            c.setOnClickListener(x -> { capture = btn[0]; redraw(); });
        }
        LinearLayout r = new LinearLayout(a); body.addView(r);
        button(a, r, t(a, "Reset all"), false, () -> { set(a, "DM_PAD_MAPPING", ""); capture = null; say(t(a, "Controller buttons reset.")); redraw(); });
        button(a, r, t(a, "Done"), true, () -> { capture = null; go("controls"); });
    }
    private static boolean remapKey(int kc, KeyEvent e) {
        if (capture == null || e.getAction() != KeyEvent.ACTION_DOWN || !PadMapping.isPadKey(e)) return false;
        Map<String, Integer> map = PadMapping.parse(GameSettings.get(act, "DM_PAD_MAPPING"));
        map.values().removeIf(v -> v == kc);   // a key drives one Switch button
        map.put(capture, kc); set(act, "DM_PAD_MAPPING", PadMapping.serialize(map)); capture = null;
        redraw(); return true;
    }

    // ---------- mods ----------
    // <files>/mods/<mod>/romfs (files that replace the game's) and <mod>/exefs/*.pchtxt (code patches for this game version), as the Switch emulators lay them out;
    // loose .pchtxt files in mods/ work too. Switching one on or off renames its folder (a leading "-" switches it off, android_main.c / loader.c); applies at the next start.
    // Load order: mods/order.txt, one name a line (without the "-"), first = wins where two mods replace the same file (android_main.c mods_romfs); mods it does not list
    // come after, by name. Notes: <mod>/notes.txt (the mod's own readme when the zip has one, or what the player writes)
    private static File modsDir(Activity a) { return new File(GameSettings.dir(a), "mods"); }
    private static String plain(File f) { String n = f.getName(); return n.startsWith("-") ? n.substring(1) : n; }
    private static List<String> order(File dir) {
        List<String> o = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "order.txt")))) { String l; while ((l = r.readLine()) != null) if (!l.trim().isEmpty()) o.add(l.trim()); } catch (IOException e) { }
        return o;
    }
    private static void saveOrder(Activity a, List<File> ms) {
        try (FileWriter w = new FileWriter(new File(modsDir(a), "order.txt"))) { for (File f : ms) w.write(plain(f) + "\n"); } catch (IOException e) { }
    }
    private static List<File> modList(Activity a) {
        File[] fs = modsDir(a).listFiles(); List<File> all = new ArrayList<>(); if (fs == null) return all;
        Arrays.sort(fs); for (File f : fs) if (f.isDirectory() && !f.getName().startsWith(".") && !f.getName().equals("romfs")) all.add(f);
        List<File> out = new ArrayList<>();
        for (String n : order(modsDir(a))) for (File f : all) if (plain(f).equals(n) && !out.contains(f)) out.add(f);
        for (File f : all) if (!out.contains(f)) out.add(f);
        return out;
    }
    private static void files(File root, File d, Set<String> out) {
        File[] fs = d.listFiles(); if (fs == null) return;
        for (File f : fs) { if (f.isDirectory()) files(root, f, out); else out.add(root.toURI().relativize(f.toURI()).getPath().toLowerCase(java.util.Locale.ROOT)); }
    }
    // for each mod that is on: the other mods that are on and replace some of the same game files, with how many
    private static Map<File, Map<File, Integer>> conflicts(List<File> ms) {
        Map<File, Set<String>> fs = new HashMap<>();
        for (File m : ms) if (!m.getName().startsWith("-")) { Set<String> s = new HashSet<>(); File r = new File(m, "romfs"); files(r, r, s); fs.put(m, s); }
        Map<File, Map<File, Integer>> out = new HashMap<>();
        for (File x : fs.keySet()) for (File y : fs.keySet()) {
            if (x == y) continue; int n = 0; for (String p : fs.get(x)) if (fs.get(y).contains(p)) n++;
            if (n > 0) out.computeIfAbsent(x, k -> new HashMap<>()).put(y, n);
        }
        return out;
    }
    private static void mods(Activity a) {
        List<File> ms = modList(a); Map<File, Map<File, Integer>> cf = conflicts(ms);
        heading(a, t(a, "Mods (%d)", ms.size()));
        if (RESTART.contains("mods")) note(a, t(a, "Mods change from the next start."));
        LinearLayout top = new LinearLayout(a); body.addView(top);
        button(a, top, t(a, "Import a mod (.zip)"), true, () -> pick(a, Intent.ACTION_OPEN_DOCUMENT, null, REQ_MOD));
        if (ms.size() > 1) button(a, top, t(a, "Order and notes"), false, () -> go("order"));
        if (ms.isEmpty()) { note(a, t(a, "No mods yet.") + " " + where(a)); return; }
        for (File m : ms) {
            boolean on = !m.getName().startsWith("-");
            LinearLayout c = card(a); LinearLayout row = titleRow(a, c, plain(m), null); row.addView(pill(a, on ? t(a, "On") : t(a, "Off"), on));
            if (cf.containsKey(m)) { TextView w = text(a, "⚠ " + t(a, "shares files with %d other mod(s)", cf.get(m).size()), 13, WARN, false); w.setPadding(0, dp(a, 4), 0, 0); c.addView(w); }
            c.setOnClickListener(v -> { if (m.renameTo(new File(m.getParentFile(), on ? "-" + plain(m) : plain(m)))) RESTART.add("mods"); redraw(); });
        }
        note(a, where(a));
    }
    private static String where(Activity a) {
        return t(a, "Put each mod in its own folder in Android/data/%s/files/mods/ — <mod>/romfs for files, <mod>/exefs for .pchtxt code patches (they must be made for %s %s).",
                 a.getPackageName(), GameSettings.game(a)[1], GameSettings.version(a));
    }
    // the load order: higher wins; each mod's notes, the files it shares, moving it, deleting it
    private static void order(Activity a) {
        List<File> ms = modList(a); Map<File, Map<File, Integer>> cf = conflicts(ms);
        heading(a, t(a, "Load order: higher wins"));
        for (int i = 0; i < ms.size(); i++) {
            File m = ms.get(i); final int k = i; LinearLayout c = card(a);
            titleRow(a, c, (i + 1) + ". " + plain(m) + (m.getName().startsWith("-") ? " (" + t(a, "off") + ")" : ""), null);
            String n = ""; try { n = new String(java.nio.file.Files.readAllBytes(new File(m, "notes.txt").toPath()), java.nio.charset.StandardCharsets.UTF_8).trim(); } catch (IOException e) { }
            TextView nt = text(a, n.isEmpty() ? t(a, "No notes.") : n, 13, SUB, false); nt.setMaxLines(6); nt.setPadding(0, dp(a, 4), 0, 0); c.addView(nt);
            Map<File, Integer> sh = cf.get(m);
            if (sh != null) for (Map.Entry<File, Integer> e : sh.entrySet()) {
                boolean wins = ms.indexOf(m) < ms.indexOf(e.getKey());
                TextView w = text(a, "⚠ " + t(a, wins ? "Replaces %d of the same files as %s: this mod's are used (it is higher)." : "Replaces %d of the same files as %s: that mod's are used (it is higher).", e.getValue(), plain(e.getKey())), 13, WARN, false);
                w.setPadding(0, dp(a, 4), 0, 0); c.addView(w);
            }
            LinearLayout r = new LinearLayout(a); c.addView(r);
            if (i > 0) button(a, r, "↑ " + t(a, "Move up"), false, () -> { java.util.Collections.swap(ms, k, k - 1); saveOrder(a, ms); RESTART.add("mods"); redraw(); });
            if (i < ms.size() - 1) button(a, r, "↓ " + t(a, "Move down"), false, () -> { java.util.Collections.swap(ms, k, k + 1); saveOrder(a, ms); RESTART.add("mods"); redraw(); });
            button(a, r, t(a, "Edit notes"), false, () -> notes(a, m));
            button(a, r, t(a, "Delete"), false, () -> confirm(a, t(a, "Delete this mod from the phone?"), () -> { deleteTree(m); ms.remove(m); saveOrder(a, ms); RESTART.add("mods"); go("order"); }));
        }
        LinearLayout r = new LinearLayout(a); body.addView(r); button(a, r, t(a, "Done"), true, () -> go("mods"));
    }
    private static void notes(Activity a, File m) {
        body.removeAllViews(); heading(a, plain(m) + " · " + t(a, "Notes"));
        LinearLayout c = card(a); EditText e = field(a, c, ""); e.setSingleLine(false); e.setMinLines(5); e.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        try { e.setText(new String(java.nio.file.Files.readAllBytes(new File(m, "notes.txt").toPath()), java.nio.charset.StandardCharsets.UTF_8)); } catch (IOException x) { }
        LinearLayout r = new LinearLayout(a); body.addView(r);
        button(a, r, t(a, "Save"), true, () -> { try (FileWriter fw = new FileWriter(new File(m, "notes.txt"))) { fw.write(e.getText().toString()); } catch (IOException x) { } go("order"); });
        button(a, r, t(a, "Cancel"), false, () -> go("order"));
    }
    private static void confirm(Activity a, String q, Runnable yes) { confirm(a, q, t(a, "Delete"), yes); }
    private static void confirm(Activity a, String q, String yesLabel, Runnable yes) {   // asked in a card at the top of the page, not a pop-up
        LinearLayout c = new LinearLayout(a); c.setOrientation(LinearLayout.VERTICAL); c.setBackground(round(CARD, dp(a, 16), dp(a, 2), WARN)); c.setPadding(dp(a, 16), dp(a, 12), dp(a, 16), dp(a, 12));
        c.addView(text(a, q, 15, TEXT, true)); LinearLayout r = new LinearLayout(a); c.addView(r);
        button(a, r, yesLabel, true, yes); button(a, r, t(a, "Cancel"), false, () -> go(page));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.bottomMargin = dp(a, 10); body.addView(c, 0, lp); scroll.scrollTo(0, 0);
    }

    // ---------- saves, online, system ----------
    // (the save's folder: the chosen player's, in the app's folder or Documents: GameSettings.activeSave. The player cannot change while the game runs)
    private static void saves(Activity a) {
        heading(a, t(a, "Saves"));
        note(a, t(a, "Player: %s. Players are changed on the setup screen, with the game closed.", Profiles.currentName(GameSettings.root(a))));
        action(a, t(a, "Export save data"), t(a, "Save in the game first: the export is the last save the game wrote."),
               () -> pick(a, Intent.ACTION_CREATE_DOCUMENT, GameSettings.saveZipName(a), REQ_EXPORT));
        action(a, t(a, "Import save data"), t(a, "Your current save is kept as a backup."), () -> pick(a, Intent.ACTION_OPEN_DOCUMENT, null, REQ_IMPORT));
        // where the save lives (android_main.c save_place, Arceus-Native-Android#8): Documents for a sync tool; copied over at the next start, the earlier save there kept as a backup
        choice(a, "DM_SAVE_SHARED", t(a, "Save folder"), new String[][] { { "", t(a, "App folder"), t(a, "App folder: Android/data, as before") },
            { "1", t(a, "Documents"), t(a, "Documents/%s/%s/save, for sync tools such as Syncthing. Your save is copied there at the next start; anything already there is kept as a backup. Needs All files access", GameSettings.docsDir(a), GameSettings.game(a)[0].toUpperCase(java.util.Locale.ROOT)) } });
    }
    // Online room (hle_relay.c, dm/server): local play with players elsewhere through a room server someone hosts (their own Railway service, or any PC); everyone enters the
    // same server address and room code. Applies from the next start; mods stay off for local play, as on Wi-Fi
    private static void online(Activity a) {
        heading(a, t(a, "Local play"));
        choice(a, "DM_LDN", t(a, "Local play"), new String[][] { { "", t(a, "Off"), t(a, "Off: the game says local play is unavailable.") },
            { "1", t(a, "On"), t(a, "On: link battles, trades and raids with phones on the same Wi-Fi.") } });
        heading(a, t(a, "Online room"));
        note(a, t(a, "Play the game's local link battles, trades and raids with friends anywhere: everyone enters the same room server and room code. Host your own server (dm/server in the project: Railway or any PC). Mods must be off."));
        String room = GameSettings.get(a, "DM_RELAY_ROOM");
        LinearLayout c = card(a); titleRow(a, c, room.isEmpty() ? t(a, "off (local play on this Wi-Fi)") : t(a, "Room: %s", room), RESTART.contains("DM_RELAY_ROOM") ? t(a, "Applies next start") : null);
        EditText srv = field(a, c, t(a, "server (address:port)")); srv.setText(GameSettings.get(a, "DM_RELAY"));
        EditText code = field(a, c, t(a, "room code")); code.setText(room);
        LinearLayout r = new LinearLayout(a); c.addView(r);
        button(a, r, t(a, "Join"), true, () -> { String sv = srv.getText().toString().trim(), cd = code.getText().toString().trim();
            if (sv.isEmpty() || cd.isEmpty()) { say(t(a, "Enter both the server and the room code.")); return; }
            GameSettings.set(a, "DM_RELAY", sv); GameSettings.set(a, "DM_RELAY_ROOM", cd.replaceAll("\\s+", "")); RESTART.add("DM_RELAY_ROOM"); go("online"); });
        if (!room.isEmpty()) button(a, r, t(a, "Leave room"), false, () -> { GameSettings.set(a, "DM_RELAY_ROOM", ""); RESTART.add("DM_RELAY_ROOM"); go("online"); });
    }
    // About: whether this copy is an official build (BuildSigner: signed with the release key), the credits, and the licences the APK carries (assets/licenses,
    //   build_apk.py). The app is GPL-3.0-or-later (its older code also MIT): its copyright and licence notice must stay with every copy, so a repack that strips this page breaks the licence
    private static String asset(Activity a, String name) {
        try (java.io.InputStream in = a.getAssets().open(name)) {
            java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream(); byte[] b = new byte[8192]; for (int n; (n = in.read(b)) > 0; ) o.write(b, 0, n); return o.toString("UTF-8");
        } catch (Exception e) { return ""; }
    }
    private static void reveal(Activity a, LinearLayout c, String label, String full) {   // a licence's text, folded until tapped
        TextView txt = text(a, full, 11, SUB, false); txt.setTypeface(Typeface.MONOSPACE); txt.setTextIsSelectable(true); txt.setVisibility(View.GONE);
        TextView b = text(a, label, 13, accent(a), true); b.setPadding(0, dp(a, 8), 0, dp(a, 2));
        b.setOnClickListener(v -> txt.setVisibility(txt.getVisibility() == View.GONE ? View.VISIBLE : View.GONE));
        c.addView(b); c.addView(txt);
    }
    private static void about(Activity a) {
        String[] app = GameSettings.app(a), sg = BuildSigner.digests(a); boolean official = BuildSigner.official(sg);
        String ver = ""; try { ver = a.getPackageManager().getPackageInfo(a.getPackageName(), 0).versionName; } catch (Exception e) { }
        String dl = "https://" + app[1] + "/releases";
        heading(a, app[0] + (ver == null || ver.isEmpty() ? "" : " v" + ver));
        LinearLayout c = card(a); titleRow(a, c, official ? t(a, "Official build") : t(a, "Unofficial build"), null);
        c.addView(text(a, official ? t(a, "Signed with the %s release key.", app[0])
                                   : t(a, "This copy was not signed by the %s project (signer %s). It may have been changed.", app[0], sg.length > 0 && sg[0].length() >= 16 ? sg[0].substring(0, 16) : "?"),
                       13, SUB, false));
        TextView link = text(a, t(a, "Official downloads: %s", dl), 13, accent(a), false); link.setPadding(0, dp(a, 6), 0, 0);
        link.setOnClickListener(v -> { try { a.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(dl))); } catch (Exception e) { } });
        c.addView(link);
        updates(a, official);
        // the credits: the copyright lines of the app's licence, then the licence itself
        String own = asset(a, "licenses/LICENSE.txt"); StringBuilder who = new StringBuilder();
        for (String l : own.split("\n")) { String s_ = l.trim();   // (not the GPL text's own copyright line, and each holder once: NOTICE and LICENSE-MIT both name them)
            if (s_.startsWith("Copyright") && !s_.contains("Free Software Foundation") && who.indexOf(s_) < 0) who.append(s_).append('\n'); }
        if (who.length() == 0) who.append("Copyright (c) 2026 jhaizhou (d2r-mobile, nxnative)\nCopyright (c) 2026 the Galar Native (formerly PKShield Android) contributors\n");
        heading(a, t(a, "Credits"));
        LinearLayout cc = card(a); cc.addView(text(a, who.toString().trim(), 14, TEXT, false));
        TextView mit = text(a, t(a, "Free software under the GNU GPL, version 3 or later (older parts also MIT). This notice must stay with every copy, and the source of every release is public."), 13, SUB, false); mit.setPadding(0, dp(a, 6), 0, 0); cc.addView(mit);
        if (!own.isEmpty()) reveal(a, cc, t(a, "Show the license"), own);
        // the third-party code and fonts (licenses/index.tsv: file, name, what it is)
        heading(a, t(a, "Third-party code"));
        for (String row : asset(a, "licenses/index.tsv").split("\n")) {
            String[] f = row.split("\t"); if (f.length < 3 || f[0].equals("LICENSE.txt")) continue;
            LinearLayout tc = card(a); titleRow(a, tc, f[1], null); tc.addView(text(a, f[2], 13, SUB, false)); reveal(a, tc, t(a, "Show the license"), asset(a, "licenses/" + f[0]));
        }
    }
    // Updates (AppUpdater.java): what the last check found, the release's own notes, and the buttons. An unofficial build is told why it gets none
    private static void updates(Activity a, boolean official) {
        heading(a, t(a, "Updates"));
        LinearLayout c = card(a);
        if (!official) { c.addView(text(a, t(a, "An unofficial build cannot update itself to an official release. Uninstall it and install the official app to get updates."), 13, SUB, false)); return; }
        AppUpdater.listener = () -> { if (dlg != null && dlg.isShowing() && page.equals("about")) redraw(); };
        String st = AppUpdater.status(a), notes = AppUpdater.notes(a);
        if (!st.isEmpty()) c.addView(text(a, st, 14, TEXT, false));
        if (!notes.isEmpty()) { TextView n = text(a, notes, 13, SUB, false); n.setPadding(0, dp(a, 6), 0, 0); c.addView(n); }
        LinearLayout row = new LinearLayout(a); c.addView(row);
        if (AppUpdater.canInstall(a)) button(a, row, t(a, "Update now"), true, () -> AppUpdater.install(a));
        if (!AppUpdater.busy()) button(a, row, t(a, "Check for updates"), false, () -> AppUpdater.check(a, true));
        boolean auto = AppUpdater.auto(a);
        button(a, c, auto ? t(a, "Look for updates when the app starts: on") : t(a, "Look for updates when the app starts: off"), false, () -> { AppUpdater.setAuto(a, !auto); redraw(); });
    }
    private static void system(Activity a) {
        heading(a, t(a, "Graphics driver"));
        action(a, t(a, "Graphics driver"), DriverPackages.label(DriverPackages.current(a)), () -> go("driver"));
        heading(a, t(a, "Language"));
        String[][] l = new String[T.LANGS.length][]; for (int i = 0; i < l.length; i++) l[i] = new String[] { T.LANGS[i][0], i == 0 ? t(a, "Auto") : T.LANGS[i][1], i == 0 ? t(a, "Auto (the phone's language)") : "" };
        choice(a, "DM_LANG", t(a, "Language"), l);
        heading(a, t(a, "Background"));
        choice(a, "DM_BACKGROUND", t(a, "Leaving the game"), new String[][] { { "", t(a, "Keep playing"), t(a, "Keep playing: the game and its sound go on in the background") },
            { "off", t(a, "Pause"), t(a, "Pause: the game stops while it is not on screen") } });
        // Quit (#317): the app otherwise stays in memory. Saves are committed atomically (hle_fs.c), so stopping at any moment keeps the last save the game made,
        //   as turning the console off does; what was not saved in the game is lost, which the card says
        action(a, t(a, "Quit the game"), t(a, "Closes the game completely"), () -> confirm(a, t(a, "Quit the game? Progress you have not saved in the game is lost, as on the console."),
            t(a, "Quit"), () -> { a.finishAndRemoveTask(); android.os.Process.killProcess(android.os.Process.myPid()); }));
        // the replay on its own thread (hle_nvn.c DM_NVN_ASYNC): the game's thread hands each frame's graphics work over instead of translating it itself (about a quarter
        //   of a frame on a slow CPU, #99). Off by default until players have run it on many phones
        heading(a, t(a, "Performance"));
        // (not for Legends: Arceus: with it the game crashed at loading screens, Arceus-Native-Android#3; android_main.c / hle_nvn.c keep it off there)
        if (!GameSettings.arceus(a)) choice(a, "DM_NVN_ASYNC", t(a, "Faster rendering"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: on for Adreno, Mali, PowerVR and Xclipse GPUs, off for others") },
            { "1", t(a, "On"), t(a, "On: the graphics work runs on its own thread, next to the game's. Not tested on every phone yet: if the game misbehaves, turn it off and tell us on GitHub") },
            { "0", t(a, "Off"), t(a, "Off: the graphics work runs on the game's own thread") } });
        // barriers between the game's draw passes (nvn_vk.c barrier_relaxed, DM_VK_BARRIER): Auto = fewer on Adreno, a full one before each pass elsewhere, where shadows
        //   flickered with fewer (#20 #31 #32). A full barrier leaves the GPU idle between passes, which cost Xclipse 530 players their frame rate (#48): their choice. From the next start
        if (GameSettings.arceus(a)) choice(a, "DM_VK_BARRIER", t(a, "Barriers between passes"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: fewer on Adreno, one before every pass on other GPUs") },
            { "relaxed", t(a, "Fewer"), t(a, "Fewer: faster, the GPU stays busy; on Xclipse, Mali and PowerVR shadows may flicker") },
            { "full", t(a, "Every pass"), t(a, "Every pass: the safest picture, slower") } });
        // a frame capture for a bug report (nvn_vk.c, Frame capture): the engine reads capture.req (frames to wait, so the menu can be closed first) and writes the ZIP
        heading(a, t(a, "Bug reports"));
        action(a, t(a, "Capture a frame"), t(a, "Close this menu within 3 seconds and stay where the problem shows: the next frame is saved, step by step, as pictures and notes in Download (a ZIP ending in frame-capture.zip). Attach it to your issue."),
               () -> { try (java.io.FileWriter w = new java.io.FileWriter(new File(GameSettings.dir(a), "capture.req"))) { w.write("90"); } catch (IOException e) { }
                       android.widget.Toast.makeText(a, t(a, "Capturing in 3 seconds: close the menu."), android.widget.Toast.LENGTH_LONG).show(); });
        // a frame graph for a performance report (nvn/fg_rec.h, the renderer's frame recorder): framegraph.req holds "<frames> <frames to wait>"; the text goes to Download
        action(a, t(a, "Record the frame's passes"), t(a, "For slow scenes: close this menu within 3 seconds and stay where the game is slow. Three frames' render passes, with their GPU time where the phone gives it, are saved in Download (a file ending in framegraph.txt). Attach it to your issue."),
               () -> { try (java.io.FileWriter w = new java.io.FileWriter(new File(GameSettings.dir(a), "framegraph.req"))) { w.write("3 90"); } catch (IOException e) { }
                       android.widget.Toast.makeText(a, t(a, "Recording in 3 seconds: close the menu."), android.widget.Toast.LENGTH_LONG).show(); });
        // the debug report (DebugBundle): logs, Android's crash records, phone / GPU / driver details in one ZIP in Download, and a pre-filled GitHub issue
        action(a, t(a, "Make a debug report"), t(a, "Logs, Android's crash records and this phone's GPU and driver details in one file in Download (a ZIP ending in debug-report.zip), and a GitHub issue with them filled in. No game files or saves."),
               () -> DebugBundle.run(a));
        // the driver check (DriverCheck.java) again at the next start: its results dropped
        action(a, t(a, "Check the graphics driver again"), t(a, "The few-second graphics driver check runs again the next time the game starts (it runs by itself after a system update or a driver change)."),
               () -> { DriverCheck.forget(GameSettings.dir(a)); android.widget.Toast.makeText(a, t(a, "The driver is checked again at the next start."), android.widget.Toast.LENGTH_LONG).show(); });
        // GPU crash tracing (vk_crumbs.h, DM_VK_BREADCRUMBS): the GPU marks each pass it finishes, so a device lost names the pass it stopped in. Slower: off by default
        choice(a, "DM_VK_BREADCRUMBS", t(a, "GPU crash tracing"), new String[][] { { "", t(a, "Off"), "" },
            { "1", t(a, "On"), t(a, "On: the GPU notes each step it finishes, so when the graphics crash the log says where. A little slower: turn it on only to reproduce a crash, then make a debug report") } });
        // the Vulkan 1.1 floor (vk_quirks.h, DM_VK_BASELINE): what an old driver runs, on this phone; for reproducing a problem only phones with old drivers have
        choice(a, "DM_VK_BASELINE", t(a, "Old-driver mode (Vulkan 1.1)"), new String[][] { { "", t(a, "Off"), "" },
            { "1", t(a, "On"), t(a, "On: the game draws the way it does on phones with older graphics drivers (slower). For testing a problem other players have; turn it off afterwards") } });
        // Mali's white scenes (#47 #53 #64 #68 #69 #72 #75): switches the engine has for narrowing it down, which players could only set by editing env.txt; each one a
        //   tester tries (with a capture) rules a cause in or out. Shown on Mali phones only
        if (DriverPackages.gpu(a).contains("mali")) {
            heading(a, t(a, "White screen tests (Mali)"));
            note(a, t(a, "Try one at a time, restart the game, and tell us on GitHub whether the picture changed (a capture helps)."));
            // (Auto: mtl_init turns it on for a Mali-G615 on ARM's driver before r49; "0" is a real Off there, for the invisible-models tests of Arceus-Native-Android#6)
            choice(a, "DM_VK_UBO_SNAPSHOT", t(a, "Copy the game's uniform data"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: on for a Mali-G615 on ARM's driver older than r49, which needed it to start") },
                { "0", t(a, "Off"), t(a, "Off: the GPU reads the game's uniform data directly (a test for invisible characters and Pokémon; if the game then closes at start, set Auto again)") },
                { "1", t(a, "On"), t(a, "On: each draw's uniform data is copied when it is recorded, instead of the GPU reading the game's memory directly") } });
            // transform feedback captures (nvn_vk.c tf_selftest.h): Auto = the start-up test on ARM's driver decides
            if (GameSettings.arceus(a)) choice(a, "DM_VK_TF_ATT", t(a, "Animated models: a render target for their capture"), new String[][] {
                { "", t(a, "Auto"), t(a, "Auto: a quick test at each start on ARM's driver decides (the log says which)") },
                { "0", t(a, "Off"), t(a, "Off: as before v0.35") },
                { "1", t(a, "On"), t(a, "On: for a driver that skips the work of a pass with nothing to draw into (invisible characters and Pokémon)") } });
            choice(a, "DM_VK_FLOAT_CONTROLS", t(a, "Exact infinities in shaders"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: on with ARM's driver (v0.52)") },
                { "0", t(a, "Off"), t(a, "Off: the shaders as before v0.52") } });
            choice(a, "DM_VK_NAN_MINMAX", t(a, "Min / max as on the Switch"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: on with ARM's driver (v0.57)") },
                { "0", t(a, "Off"), t(a, "Off: the shaders as before v0.57") } });
            choice(a, "DM_VK_FMZ", t(a, "Multiply by zero as on the Switch"), new String[][] { { "", t(a, "Auto"), t(a, "Auto: on with PanVK (black patches), off with the phone's own Mali driver") },
                { "1", t(a, "On"), t(a, "On: a multiply with a zero gives zero even when the other value is infinite, as the Switch's GPU does (a test for white or glowing surfaces; a little slower)") },
                { "0", t(a, "Off"), t(a, "Off: plain multiplies, as before v0.74") } });
            // the white-screen probe (nvn_spv.c spv_probe, #215): one kind of value clamped in every fragment shader; the run where the white goes names the kind
            choice(a, "DM_VK_PROBE", t(a, "White-screen probe"), new String[][] { { "", t(a, "Off"), "" },
                { "samples", t(a, "Textures"), t(a, "Textures: every texture read is limited to a sane range. If the white goes away, tell us: a texture is read wrong") },
                { "inputs", t(a, "Inputs"), t(a, "Inputs: every value the vertex shader hands over is limited. If the white goes away, tell us") },
                { "div", t(a, "Divisions"), t(a, "Divisions: every division is limited. If the white goes away, tell us") },
                { "output", t(a, "Output"), t(a, "Output: what each shader writes is limited. If the white goes away, tell us") },
                { "mul", t(a, "Multiplies"), t(a, "Multiplies: every multiply result is limited. If the white goes away, tell us") },
                { "add", t(a, "Additions"), t(a, "Additions: every add / subtract result is limited. If the white goes away, tell us") },
                { "fma", t(a, "Multiply-adds"), t(a, "Multiply-adds: every fused multiply-add result is limited. If the white goes away, tell us") },
                { "nanfix", t(a, "NaN fix"), t(a, "NaN fix: broken values the shaders write become 0 instead of turning the picture white. Tell us how it looks") },
                { "nanfix,nantex", t(a, "NaN fix + textures"), t(a, "NaN fix + textures: the same, and broken values read from textures become 0 too. Tell us how it looks") },
                { "f16target", t(a, "Float target"), t(a, "Float target: the lit scene stored in a 16-bit float picture instead of the packed one. If the white goes away, tell us") } });
            choice(a, "DM_VK_DEPTH_DISCARD", t(a, "Keep unused depth in tile memory"), new String[][] { { "", t(a, "Off"), "" },
                { "1", t(a, "On"), t(a, "On: depth that nothing reads afterwards is not written back to memory (faster on Mali; a test: tell us if anything flickers)") } });
            // the float-target routes (nvn_vk.c b10_on), Sword / Shield's white lit scene. Auto = the white-screen check's (mali_white_vk.inc: route A by default on ARM's
            //   own driver with Sword / Shield, route B when the check found A white, then the PanVK offer); On / Off are set in env.txt and win over it. Not offered for
            //   Legends: Arceus (its lit scene is not white on Arm's driver, and it draws its G-buffer and bloom in R11G11B10F, which the wider format makes twice the
            //   size) nor Scarlet / Violet (not known to use the format). One alone does not tell the format from the compression (RGBA16F may get none on some GPUs):
            //   the check tries both in turn by itself, so the note above them asks players for nothing (there are no testers)
            if (GameSettings.galar(a)) {
                note(a, t(a, "Bright scenes: two fixes for the white screen on ARM's own Mali driver. Auto lets the game pick one and check the picture by itself."));
                choice(a, "DM_VK_B10_AS_RGBA16", t(a, "Bright scenes in a wider format"), new String[][] {
                    { "", t(a, "Auto"), t(a, "Auto: on with ARM's own Mali driver for Sword / Shield; the game checks the picture while you play and moves to the second fix if it stays white") },
                    { "1", t(a, "On"), t(a, "On: the lit scene is drawn in a format with more room (RGBA16F instead of R11G11B10F), a test for white or flickering pictures; uses a little more memory") },
                    { "0", t(a, "Off"), t(a, "Off: the lit scene in its own packed format (R11G11B10F)") } });
                // the other float-target route (nvn_vk.c tex_new, DM_VK_B10_NOCOMPRESS): R11G11B10F kept, its render targets without framebuffer compression (Arm's AFBC)
                choice(a, "DM_VK_B10_NOCOMPRESS", t(a, "Bright scenes without compression"), new String[][] {
                    { "", t(a, "Auto"), t(a, "Auto: used when the game finds that the first fix did not take on ARM's own Mali driver") },
                    { "1", t(a, "On"), t(a, "On: the lit scene keeps its format but is stored without the GPU's framebuffer compression (AFBC), a test for white pictures; uses more memory bandwidth") },
                    { "0", t(a, "Off"), t(a, "Off: the framebuffer compression the driver chooses") } });
            }
            choice(a, "DM_VK_NO_PASS_MERGE", t(a, "Merge render passes"), new String[][] { { "", t(a, "On"), "" },
                { "1", t(a, "Off"), t(a, "Off: every render target change starts a new pass") } });
        }
        // Exploding polygons on older Adreno drivers (#34 #46: Adreno 710, storage buffers aligned to 64): a storage buffer the game places off that alignment is
        //   given to the GPU as a copy taken when the draw is recorded (nvn_vk.c, "bound as a snapshot"), which misses what the GPU wrote earlier in the frame.
        //   On: copied on the GPU, in order, after those writes (DM_VK_SSBO_GPU_COPY). A test until players confirm it; shown on Adreno phones
        if (DriverPackages.gpu(a).contains("adreno")) {
            heading(a, t(a, "Model tests (Adreno)"));
            note(a, t(a, "For stretched or exploding polygons. Restart the game after changing it, and tell us on GitHub whether they're gone."));
            choice(a, "DM_VK_SSBO_GPU_COPY", t(a, "Copy shared data on the GPU"), new String[][] { { "", t(a, "Off"), "" },
                { "1", t(a, "On"), t(a, "On: data the game places off the driver's alignment is copied on the GPU, after what the GPU wrote before it, instead of on the CPU (a test for exploding polygons on older Adreno phones)") } });
        }
    }
    // the graphics driver: the phone's own, an installed package (Turnip, PanVK...), a new package from the file picker, or the releases page for this GPU; from the next start
    private static void driver(Activity a) {
        List<String[]> pk = DriverPackages.installed(a); String cur = DriverPackages.current(a); String[] src = DriverPackages.source(a);
        heading(a, t(a, "Graphics driver"));
        if (RESTART.contains("driver")) note(a, t(a, "The new driver is used from the next start."));
        driverRow(a, t(a, "The phone's own driver"), cur.isEmpty(), () -> DriverPackages.useSystem(a));
        for (String[] p : pk) driverRow(a, p[0], p[1].equals(cur), () -> { String why = DriverPackages.mismatch(a, new File(p[1]));
            if (why != null) android.widget.Toast.makeText(a, t(a, "Not used:") + " " + why, android.widget.Toast.LENGTH_LONG).show(); else DriverPackages.use(a, new File(p[1])); });
        LinearLayout r = new LinearLayout(a); body.addView(r);
        button(a, r, t(a, "Install a driver package (.zip)"), true, () -> pick(a, Intent.ACTION_OPEN_DOCUMENT, null, REQ_DRIVER));
        if (src != null) button(a, r, src[0], false, () -> a.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(src[1]))));
        if (DriverPackages.isTurnip(cur)) {
            heading(a, t(a, "Turnip options (from the next start)"));
            Set<String> on = DriverPackages.turnipOptions(a);
            for (String[] o : DriverPackages.TURNIP_OPTIONS) {
                boolean v = on.contains(o[0]); LinearLayout c = card(a); LinearLayout row = titleRow(a, c, o[1], null); row.addView(pill(a, v ? t(a, "On") : t(a, "Off"), v));
                c.setOnClickListener(x -> { if (v) on.remove(o[0]); else on.add(o[0]); DriverPackages.setTurnipOptions(a, on); RESTART.add("driver"); redraw(); });
            }
        }
        LinearLayout d = new LinearLayout(a); body.addView(d); button(a, d, t(a, "Done"), false, () -> go("system"));
    }
    private static void driverRow(Activity a, String name, boolean on, Runnable use) {
        LinearLayout c = card(a); LinearLayout row = titleRow(a, c, name, null);
        if (on) { row.addView(text(a, "✓", 18, accent(a), true)); c.setBackground(round(CARD, dp(a, 16), dp(a, 2), accent(a))); }
        c.setOnClickListener(v -> { use.run(); RESTART.add("driver"); redraw(); });
    }

    // ---------- files: save data out and in, mods and drivers in (the system file picker; GameActivity.onActivityResult hands the answer here) ----------
    static final int REQ_EXPORT = 101, REQ_IMPORT = 102, REQ_MOD = 103, REQ_DRIVER = 104, REQ_LSFG = 105;
    private static void pick(Activity a, String action, String name, int req) {
        // (to open, any file: ZIPs saved by browsers and chat apps are often typed otherwise, and the picker greyed them out; a save ZIP is checked when read)
        Intent i = new Intent(action); i.addCategory(Intent.CATEGORY_OPENABLE); i.setType(Intent.ACTION_OPEN_DOCUMENT.equals(action) ? "*/*" : "application/zip");
        if (name != null) i.putExtra(Intent.EXTRA_TITLE, name);
        a.startActivityForResult(i, req);
    }
    static boolean onResult(Activity a, int req, int res, Intent data) {
        if (req != REQ_EXPORT && req != REQ_IMPORT && req != REQ_MOD && req != REQ_DRIVER && req != REQ_LSFG) return false;
        Uri u = res == Activity.RESULT_OK && data != null ? data.getData() : null; if (u == null) return true;
        File files = GameSettings.dir(a);
        new Thread(() -> {
            String msg;
            try {
                if (req == REQ_DRIVER) msg = DriverPackages.install(a, u, displayName(a, u));
                else if (req == REQ_LSFG) {   // the DLL read whole (about 3 MB), its shaders converted into files/lsfg (android_main.c DM_LSFG_DIR)
                    java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
                    try (InputStream in = a.getContentResolver().openInputStream(u)) { byte[] b = new byte[1 << 16]; int k; long tot = 0;
                        while ((k = in.read(b)) > 0) { bo.write(b, 0, k); if ((tot += k) > (64L << 20)) throw new IOException("the file is too large for Lossless.dll"); } }
                    String why = nativeLsfgImport(bo.toByteArray(), new File(GameSettings.root(a), "lsfg").getPath());
                    msg = why == null ? t(a, "Lossless Scaling imported. Choose it under Frame generation.") : t(a, "Could not import Lossless Scaling: %s", why); }
                else if (req == REQ_EXPORT) {
                    try (OutputStream o = a.getContentResolver().openOutputStream(u, "wt"); ZipOutputStream z = new ZipOutputStream(o)) {
                        File save = GameSettings.activeSave(a).getCanonicalFile(); int n = zipTree(save, save, z); msg = t(a, "Exported %d save file(s).", n); }
                } else if (req == REQ_IMPORT) {
                    try (InputStream in = a.getContentResolver().openInputStream(u)) {
                        int n = SaveImport.install(in, new File(GameSettings.saveRoot(a), "save_import"), displayName(a, u));
                        msg = t(a, "Imported %d save file(s). Close the game and start it again to load it (your current save is kept as a backup).", n) + " (" + SaveImport.lastFiles + ")"; }
                } else {
                    String name = displayName(a, u).replaceAll("(?i)\\.zip$", "").replaceAll("[^A-Za-z0-9 ._()\\[\\]-]", "_").trim();
                    if (name.isEmpty() || name.startsWith(".") || name.startsWith("-")) name = "mod";
                    File dest = new File(new File(files, "mods"), name);
                    try (InputStream in = a.getContentResolver().openInputStream(u)) { int n = installMod(in, dest);
                        msg = t(a, "Mod \"%s\" installed (%d files). It is used from the next start.", name, n); }
                }
            } catch (IOException | SecurityException e) {
                msg = t(a, req == REQ_EXPORT ? "Could not export the save: %s" : req == REQ_IMPORT ? "Could not import the save: %s" : "Could not install the mod: %s", e.getMessage()); }
            final String m = msg;
            a.runOnUiThread(() -> {   // (the answer in the panel's status line, on the page it belongs to)
                if (dlg == null) open(a, null);
                if (req == REQ_MOD) { RESTART.add("mods"); go("mods"); } else if (req == REQ_DRIVER) go("driver"); else if (req == REQ_LSFG) redraw(); else go("saves");
                say(m);
            });
        }).start();
        return true;
    }
    private static String displayName(Activity a, Uri u) {
        try (android.database.Cursor c = a.getContentResolver().query(u, new String[] { android.provider.OpenableColumns.DISPLAY_NAME }, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0); } catch (Exception e) { }
        return "mod";
    }
    private static int zipTree(File root, File dir, ZipOutputStream z) throws IOException {
        File[] cs = dir.listFiles(); if (cs == null) throw new IOException("could not read " + dir); int n = 0;
        for (File f : cs) { File cf = f.getCanonicalFile(); if (!f.getAbsolutePath().equals(cf.getPath())) continue;   // (links stay out)
            if (f.isDirectory()) { n += zipTree(root, f, z); continue; }
            z.putNextEntry(new ZipEntry(root.toURI().relativize(f.toURI()).getPath()));
            try (InputStream in = new java.io.FileInputStream(f)) { byte[] b = new byte[1 << 16]; int k; while ((k = in.read(b)) > 0) z.write(b, 0, k); }
            z.closeEntry(); n++; }
        return n;
    }
    // A mod zip into mods/<name>/ with romfs/ and exefs/ at its top, whichever way the zip holds them: at its root, inside one folder (the mod's name), or the Atmosphere
    // layout (atmosphere/contents/<title ID>/romfs); loose .pchtxt files go to exefs/. The mod's own readme (readme*, info*, notes*: .txt / .md) becomes its notes.txt.
    // Entries are checked to stay inside the folder; at most 8 GB
    static int installMod(InputStream source, File dest) throws IOException {
        File tmp = new File(dest.getParentFile(), "." + dest.getName() + ".part"); deleteTree(tmp); tmp.mkdirs();
        int n = 0; long total = 0; String root = tmp.getCanonicalPath() + File.separator; boolean noted = false;
        try (ZipInputStream z = new ZipInputStream(source)) { ZipEntry e; byte[] b = new byte[1 << 16];
            while ((e = z.getNextEntry()) != null) {
                String p = e.getName().replace('\\', '/'); String rel = modPath(p);
                if (rel == null && !e.isDirectory() && !noted && isReadme(p)) {   // (the first readme, up to 64 KB)
                    java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream(); int k; while ((k = z.read(b)) > 0 && bo.size() < (64 << 10)) bo.write(b, 0, k);
                    try (OutputStream o = new FileOutputStream(new File(tmp, "notes.txt"))) { o.write(bo.toByteArray()); } noted = true; continue;
                }
                if (rel == null || e.isDirectory()) continue;
                File out = new File(tmp, rel); if (!out.getCanonicalPath().startsWith(root)) throw new IOException("the zip has a path outside its folder: " + p);
                out.getParentFile().mkdirs();
                try (OutputStream o = new FileOutputStream(out)) { int k; while ((k = z.read(b)) > 0) { total += k; if (total > (8L << 30)) throw new IOException("the mod is larger than 8 GB"); o.write(b, 0, k); } }
                n++;
            } }
        if (n == 0) { deleteTree(tmp); throw new IOException("no romfs, exefs or .pchtxt files in it"); }
        deleteTree(dest); if (!tmp.renameTo(dest)) throw new IOException("could not move it into place");
        return n;
    }
    static boolean isReadme(String p) {
        String last = p.substring(p.lastIndexOf('/') + 1).toLowerCase(java.util.Locale.ROOT);
        return (last.startsWith("readme") || last.startsWith("info") || last.startsWith("notes")) && (last.endsWith(".txt") || last.endsWith(".md")) && !p.contains("..");
    }
    // the path inside the mod folder for a zip entry: from its romfs/ or exefs/ part on; a .pchtxt elsewhere goes to exefs/; anything else is left out
    static String modPath(String p) {
        String[] parts = p.split("/");
        for (int i = 0; i < parts.length - 1; i++) { String q = parts[i].toLowerCase(java.util.Locale.ROOT);
            if (q.equals("romfs") || q.equals("exefs")) { StringBuilder sb = new StringBuilder(q);
                for (int j = i + 1; j < parts.length; j++) { if (parts[j].equals("..")) return null; sb.append('/').append(parts[j]); } return sb.toString(); } }
        // a mod packed from the game's own top folders, without a romfs/ above them (Team Seri's Scarlet / Violet mods: world/scene/...): those go under romfs/
        for (int i = 0; i < parts.length - 1; i++) if (ROMFS_TOPS.contains(parts[i].toLowerCase(java.util.Locale.ROOT))) { StringBuilder sb = new StringBuilder("romfs");
            for (int j = i; j < parts.length; j++) { if (parts[j].equals("..")) return null; sb.append('/').append(parts[j]); } return sb.toString(); }
        String last = parts[parts.length - 1];
        return last.toLowerCase(java.util.Locale.ROOT).endsWith(".pchtxt") && !last.contains("..") ? "exefs/" + last : null;
    }
    private static final Set<String> ROMFS_TOPS = new HashSet<>(Arrays.asList("world", "chara", "pokemon", "field", "field_graphic", "ui", "message", "script", "effect",
        "avalon", "ai", "gfx", "obj", "system_resource", "demo", "sound", "shader", "arc", "bin"));
    private static void deleteTree(File f) { File[] cs = f.listFiles(); if (cs != null) for (File c : cs) deleteTree(c); f.delete(); }
}
