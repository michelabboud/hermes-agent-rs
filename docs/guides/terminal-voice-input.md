# Voice input in the terminal

In a build with voice support, use `/voice on` to check the recording backend and
`/voice status` to see the active shortcut. The default is Ctrl+B. To use Alt+Escape,
set the following in the active profile's configuration and run `/reload`.

```yaml
voice:
  record_key: alt+esc
```

Ctrl+Escape and Ctrl+Alt+Escape also work when the terminal distinguishes them.
Plain Escape remains available to cancel, interrupt or rewind. A prompt or dialog
that owns the keyboard takes precedence over recording shortcuts.

In draft mode a transcript is inserted at the cursor. Existing folded pastes keep
their contents and positions relative to the surrounding text. In direct mode
a transcript is a chat message. Saying `/help` sends that text to the model even
when it waits behind a typed command or is force-sent from the queue. Type
`/help` yourself to invoke the command.
