"""Claude as teacher and secondary comparator: the spend guard, the API client and the search policy.

Every call goes through budget.BudgetGuard. The anthropic SDK is imported
only inside client.ClaudeClient when no fake is given, so tests run without
it; the API key is read from its file at call time and never logged.
"""
