from app.models.metadata import (
    ARMMetadata,
    ScientificVariable,
)
from app.models.scientific import (
    ScientificFileMetadata,
)


def enrich_metadata(
    products: list[ARMMetadata],
    scientific_files: list[ScientificFileMetadata],
) -> list[ARMMetadata]:

    files_by_product: dict[
        str,
        list[ScientificFileMetadata],
    ] = {}

    for scientific_file in scientific_files:
        if scientific_file.source_kind != "arm":
            continue

        if not scientific_file.association_verified:
            continue

        if not scientific_file.association_evidence:
            continue

        product_id = scientific_file.product_id

        if not product_id:
            continue

        files_by_product.setdefault(
            product_id,
            [],
        ).append(scientific_file)

    output: list[ARMMetadata] = []

    for product in products:
        enriched = product.model_copy(deep=True)

        if product.record_type != "product" or not product.source_identifier:
            output.append(enriched)
            continue

        related_files = files_by_product.get(
            product.source_identifier,
            [],
        )

        known_variables = {
            (
                variable.name,
                variable.standard_name,
                variable.units,
            )
            for variable in enriched.variables
        }

        for scientific_file in related_files:
            for variable in scientific_file.variables:
                if variable.role != "measurement":
                    continue

                key = (
                    variable.name,
                    variable.standard_name,
                    variable.units,
                )

                if key in known_variables:
                    continue

                enriched.variables.append(
                    ScientificVariable(
                        name=variable.name,
                        standard_name=variable.standard_name,
                        description=variable.long_name,
                        units=variable.units,
                        evidence="netcdf",
                    )
                )

                known_variables.add(key)

        output.append(enriched)

    return output
