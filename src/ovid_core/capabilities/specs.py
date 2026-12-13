from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import JsonValue, SecretStr

from ovid_core.capabilities.base import BaseCapability
from ovid_core.capabilities.budget import RequestBudgetCapability
from ovid_core.config.models import CapabilitySpecConfig
from ovid_core.credentials.models import CredentialRef
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import ConfigurationError, CredentialError


class CapabilityTypeRegistry:
    """Map serialization names to the capability types that configuration can build."""

    def __init__(self, capability_types: Iterable[type[BaseCapability[Any]]] = ()) -> None:
        self._types: dict[str, type[BaseCapability[Any]]] = {}

        for capability_type in (RequestBudgetCapability, *capability_types):
            name = capability_type.get_serialization_name()
            if name is None:
                raise ConfigurationError(
                    f'Capability type {_get_qualified_name(capability_type)} has no serialization name'
                )
            if name in self._types:
                message = (
                    f'Capability types {_get_qualified_name(self._types[name])} and '
                    f'{_get_qualified_name(capability_type)} '
                    f'share the serialization name {name!r}'
                )
                raise ConfigurationError(message)
            self._types[name] = capability_type

    async def build(
        self,
        spec: CapabilitySpecConfig,
        *,
        credentials: Mapping[str, CredentialRef],
        resolver: CredentialResolver | None,
    ) -> BaseCapability[Any]:
        capability_type = self._types.get(spec.type)
        if capability_type is None:
            known = ', '.join(sorted(self._types))
            raise ConfigurationError(f'Unknown capability type {spec.type!r}. Known capability types: {known}')

        args = {
            name: await _resolve_argument(spec.type, value, credentials=credentials, resolver=resolver)
            for name, value in spec.args.items()
        }
        try:
            return capability_type.from_spec(**args)
        except Exception as error:
            raise ConfigurationError(f'Capability type {spec.type!r} rejected its arguments: {error}') from error


async def _resolve_argument(
    type_name: str,
    value: JsonValue,
    *,
    credentials: Mapping[str, CredentialRef],
    resolver: CredentialResolver | None,
) -> JsonValue | SecretStr:
    if not isinstance(value, dict) or value.keys() != {'credential'} or not isinstance(value['credential'], str):
        return value

    name = value['credential']
    reference = credentials.get(name)
    if reference is None:
        raise ConfigurationError(f'Capability type {type_name!r} refers to unknown credential {name!r}')
    if resolver is None:
        raise CredentialError(f'Capability type {type_name!r} credential references require a credential resolver')

    return await resolver.resolve(reference)


def _get_qualified_name(capability_type: type[BaseCapability[Any]]) -> str:
    return f'{capability_type.__module__}.{capability_type.__qualname__}'
