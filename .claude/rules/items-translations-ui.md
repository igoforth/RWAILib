---
paths:
  - "AIItems/**"
  - "UI/**"
  - "Languages/**"
  - "**/*.cs"
  - "**/*.xml"
---

# RWAILib — AIItems, translations, and RimWorld UI

## AIItems (art, books, epitaphs, relic legends)

- An artwork is described **only when the player opens its Art tab** (`ITab_Art.FillTab` postfix → `UpdateItemDescriptions.Viewed`). Other callers of `CompArt.GenerateImageDescription` (craft letter, info card, tooltips) keep the game's text and send nothing.
- **Never write the game's fields** (`CompArt.titleInt` etc.); nothing of ours reaches the save. `ArtDisplay_Patch` transpiles the displays to `ArtDisplay.Title`/`Description`, which show the stored text or the game's own.
- `ArtView` (pure) decides: a stored `ArtText` is current when it is in the game's language and, for a kept title (`KeptTitle`: unique weapon name or styled thing's precept label), written for that title. Another language means describe again (no translation).
- Input: the game's title and description without rich-text tags (`ArtFacts.Text`), `KeepTitle`, the `ArtPiece` from `ArtReader.Piece` (labels, the tale's record when the image tells one), and the artist (`ArtReader.Author`, with their card when exactly one pawn has that full name).
- Lookups never touch the ledger: `ArtShelf` holds the current game's texts, filled on load. Results store via `ArtState.Set` (`art` state row + `ArtDescribed` event) on the game thread, dropped when the session changed.
- `Enrichments` categories (`Art`, `Books`, `Epitaphs`, `Relics`) are toggled in `AIItemsSettings` / `ItemsSettingsPage`; off means no jobs and the game's text; rows stay.
- Gated on Online and `AICoreMod.NoticeRead(ProviderNotice.ArtistsVersion)`; a sarcophagus plate with someone in it (`ArtReader.Deceased`: name, date of death, `ProfileService.Card`, sent as `ArtPiece.Deceased`) on `BuriedVersion`. Plates ride on the `Art` switch.
- Books mirror art: `ITab_Book.FillTab` postfix → `UpdateBookDescriptions.Viewed` → `Job.BookDescription` (facts from `BookReader` as `BookFacts`), stored as state kind `book` with its language and no event, gated on `BooksVersion`. `BookShelf` (keyed by thingIDNumber) feeds `BookDisplay_Patch` (label getters, `DrawBookDescPanel`) and `Book_DescriptionDetailed_Patch`; they show the stored text **only while `BookDisplay.Drawing`** (set around `Root.OnGUI`), so text the game builds while ticking (messages, quests, tales) keeps the game's title and never reaches the save.
- Epitaphs: a burial (`Building_Grave.Notify_HauledTo`) or a grave selected without a current epitaph (`GetInspectString`) calls `UpdateEpitaphs.Consider`, for the known dead only (named, `ProfileService.Eligible`, a `ProfileService.Card`). After a writer flush it sends `Job.Epitaph` (the builder reads the pawn's own death through `LedgerQuery.DeathOf`). The line is tokenized against `GameNames.ForJob`, stored as kind `epitaph` keyed `pawn:<id>` (it follows the person, not the stone), and shown as one inspect-string line.
- Relic legends (Ideology): selecting a relic, its info card (`SpecialDisplayStats` adds a Legend row) or hovering it on the ideoligion page calls `UpdateRelicLegends.Seen` → `Job.RelicLegend` (the ideoligion's description as canon), stored as kind `relic` keyed `Precept_<ID>`. A legend is current only in the game's language and while its `Basis` hash (ideoligion name and description, relic name) matches; the tooltip shows it only while `DisplayPass.Drawing`.
- Shared plumbing: `ItemShelf<T>`, `ItemFlights<T>` and `DisplayPass` (`ItemShelf.cs`). Gates: `ProviderNotice.EpitaphsVersion` and `RelicsVersion` (5).

## Translations

26 languages besides English, machine-translated through OpenRouter (`OPENROUTER_API_KEY`) by PEP 723 `translate.py` scripts that translate only what is missing (`--no-translate`, `--all`, `--language`).

- `cd AICore && uv run Tools/translate.py` (same in `AIItems/`, `AIConversations/`; the three scripts are identical copies — keep them so) regenerates `Languages/*/Keyed/*.xml` from `Languages/English` (`--key` to limit). Put a comment right before a key in the English file to give context (what it is, what each `{n}` is); short or ambiguous prompt words (`RWAI_Conv*`, `RWAI_Card*`, `RWAI_Draft*`) need one.
- `Languages/<lang>/Keyed/Prompts.xml` holds the prompt strings (`RWAI_Prompt*`). Their translations were carried over from the retired server's catalogues; a new or changed prompt key goes through the same `translate.py` run as any other key.

## UI (`AICore/Source/UI/`)

- Layout math lives in pure `*Layout` types (`ButtonRowLayout`, `NoticeLayout`, `StatusBarLayout`, `ShelfLayout`, `WelcomeLayout`, `SettingsRowLayout`, `ProfileTabLayout`, `BioToggleLayout`, `DevLogLayout`, `StatusChipLayout`); test those, draw in the thin widget classes. Every button row goes through `ButtonRowLayout`; every settings row through `SettingsRowLayout`.
- `Notice` is the dialog base (`Welcome`, `ProviderNotice`, `ErrorNotice`, `Confirmation`, `InfoNotice`). `Confirmation.AskAsync` asks from any thread.
- Settings: `SettingsPage` (status bar, accounts strip `AccountsRow`, card shelf `CardShelf`). Feature mods add a card by implementing `ISettingsCardProvider` (`SettingsCard.cs`); discovery is automatic. `RuntimeCardPage` is configuration only; actions live in the status bar and accounts strip. The strip's Claude Code line never switches providers (the Runtime card's "Answers come from" does); for the managed copy it ends with Uninstall, behind a destructive `Confirmation`, which leaves the row at "Not installed" [Install for you].
- `ProviderNotice` must be read (at the version a job needs, `AICoreMod.NoticeRead`) before a hosted provider is used. Bump `ProviderNotice.Version` when what leaves the computer changes, and gate the new job on that version.
- Player-facing text: plain words for what the mod does, nothing about internals or unbuilt features. Raw provider text never shows inline (use `ErrorNotice`'s Details).
