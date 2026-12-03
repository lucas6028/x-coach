import { useState } from "react";
import { useI18n } from "../../lib/i18n";
import { cancelSpeech, loadVoiceEnabled, saveVoiceEnabled, voiceSupported } from "../../lib/voice";
import LanguageSelect from "./LanguageSelect";
import { PaneRows, PaneTitle, SettingRow } from "./parts";

// Language. This is now the ONLY place to change it anywhere in the app — the chrome used to
// carry a duplicate picker in the top row, and the appearance row beside it is gone with the
// theme system. Which is why it sits in the pane that opens by default rather than behind a
// category, and why the LINE app (no navbar at all — see components/LiffAppShell) is no worse off.
//
// Voice feedback shares the pane: the record screen has its own mute button, but that only exists
// while the camera is open, and the post-analysis readout needs an off switch reachable any time.
export default function PreferencesSection() {
  const { t } = useI18n();
  const supported = voiceSupported();
  const [voiceOn, setVoiceOn] = useState(loadVoiceEnabled);
  const toggleVoice = () => {
    const next = !voiceOn;
    saveVoiceEnabled(next);
    if (!next) cancelSpeech();
    setVoiceOn(next);
  };
  return (
    <section>
      <PaneTitle>{t("settings.preferences")}</PaneTitle>
      <PaneRows>
        <SettingRow label={t("settings.language")}>
          <LanguageSelect />
        </SettingRow>
        <SettingRow
          label={t("settings.voice")}
          hint={t(supported ? "settings.voiceDesc" : "settings.voiceUnsupported")}
        >
          <button
            type="button"
            role="switch"
            aria-checked={supported && voiceOn}
            aria-label={t("settings.voice")}
            disabled={!supported}
            onClick={toggleVoice}
            className={`relative h-6 w-11 rounded-full transition-colors disabled:opacity-40 ${
              supported && voiceOn ? "bg-primary" : "bg-content/20"
            }`}
          >
            <span
              className={`absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white transition-transform ${
                supported && voiceOn ? "translate-x-5" : ""
              }`}
            />
          </button>
        </SettingRow>
      </PaneRows>
    </section>
  );
}
