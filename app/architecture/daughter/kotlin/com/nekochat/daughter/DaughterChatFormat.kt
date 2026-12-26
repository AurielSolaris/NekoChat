// SPDX-FileCopyrightText: 2026 AurielSolaris
// SPDX-License-Identifier: GPL-3.0-or-later

package com.nekochat.daughter

import com.nekochat.engine.ChatFormat
import com.nekochat.engine.ChatTurn

object DaughterChatFormat : ChatFormat {
    override val usesPersona = false

    override fun build(userName: String, persona: String, turns: List<ChatTurn>): String {
        val prefix = turns.lastOrNull()?.user.orEmpty()
        return if (prefix.startsWith("~")) prefix else "~$prefix"
    }

    override fun stopSequences(userName: String): List<String> = emptyList()
}
