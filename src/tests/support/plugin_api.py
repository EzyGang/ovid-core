"""The names of the plugin API v1. The table in `docs/content/api/plugins.md` lists the same names."""

PLUGIN_API_V1: dict[str, tuple[str, ...]] = {
    'ovid_core.capabilities.base': ('BaseCapability', 'CapabilityContributions'),
    'ovid_core.errors': ('ToolExecutionError',),
    'ovid_core.hooks': (
        'BaseToolHook',
        'Deny',
        'Proceed',
        'RequireApproval',
        'ToolCall',
        'ToolCallSource',
        'ToolDecision',
    ),
    'ovid_core.models': ('BaseModel',),
    'ovid_core.plugins': (
        'CapabilityFactory',
        'OvidPlugin',
        'PluginActivationContext',
        'ScopedPluginRegistrar',
        'ServiceCapability',
    ),
    'ovid_core.read': (
        'FormatHandler',
        'Resource',
        'ResourceBacking',
        'ResourceErrorKind',
        'ResourceLimits',
        'ResourceReadError',
        'ResourceReadTier',
        'ResourceRequest',
        'ResourceSelectors',
        'ResourceSource',
        'ResourceSpec',
        'SchemeHandler',
    ),
    'ovid_core.runtime': ('ConversationId', 'RunContext', 'RunId'),
    'ovid_core.services': ('AgentServiceKey', 'AgentServiceRef', 'AgentServiceRequirement', 'AgentServices'),
    'ovid_core.tools.access': ('CallAccess', 'CommandAccess', 'PathAccess', 'ResourceAccess'),
    'ovid_core.tools.base': ('BaseTool', 'EnqueuePriority', 'ToolExecutionContext', 'ToolPresentation'),
    'ovid_core.tools.models': ('ToolApproval', 'ToolEffect', 'ToolResult'),
    'ovid_core.workspace_root': ('WORKSPACE_ROOT_SERVICE_KEY', 'WorkspaceRoot'),
}

# Ovid Core calls the methods of these classes, so a plugin that overrides a method must accept every argument.
IMPLEMENTED_BY_PLUGINS = frozenset(
    {
        'BaseCapability',
        'BaseTool',
        'BaseToolHook',
        'CapabilityFactory',
        'FormatHandler',
        'OvidPlugin',
        'SchemeHandler',
        'ServiceCapability',
    }
)

MEMBERS_OUTSIDE_API: dict[str, frozenset[str]] = {
    'AgentServices': frozenset({'__init__', 'bindings', 'get_binding', 'validate'}),
    'BaseCapability': frozenset({'build_descriptor'}),
    'BaseTool': frozenset({'build_descriptor'}),
    'CallAccess': frozenset({'validate_complete'}),
    'CapabilityContributions': frozenset({'toolsets'}),
    'ScopedPluginRegistrar': frozenset(
        {
            '__init__',
            'commit',
            'register_service_configurator',
            'register_service_provider',
            'register_session_hooks',
        }
    ),
    'ServiceCapability': frozenset({'build_descriptor'}),
}
