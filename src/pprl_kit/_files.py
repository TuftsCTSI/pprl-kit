"""Name every file that the roles' commands read and write.

The names are fixed, so each role's guide can give them exactly. These rules
hold for every file:

1. Generated files never change names. A file is saved under the same name
   by the role that writes it and by every role that receives it.
2. Everything a role must send is written to outbox/<role>/, where the role
   that receives it is the coordinator, the link agent, the merge agent, the
   recipient or a site. A log file may be shared if required for
   troubleshooting. All other files must never be shared.
3. No generated file or folder name has a space. Names use underscores and
   dots.

Every other file, including inputs and received files, is in the workspace
folder itself.

``FILES`` names each file once, along with the role it is sent to. A command's
help, each role's guide, and what init and destroy say about a workspace's
files all take their file names from it.
"""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _names
from ._coordinator_files import bundle_name
from ._pprl_file import file_name
from ._shared import OUTBOX, Role, outbox

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# The exports that a site participant writes to the workspace: the patient
# file, and a folder holding the tables the project merges.
PATIENTS = "patients.csv"
TABLES = "tables"
# The placeholder for the site's name in the file names in FILES, and for
# the site as the role a file is sent to.
SITE = "{site}"


@dataclass(frozen=True)
class File:
    """A file that the roles' commands read or write.

    It records the file's name in a workspace, with SITE where the name
    contains a site. It also records the role it is sent to, if any (SITE
    for the site the file is for), and whether it is a folder holding one
    CSV file per table. The role that writes a file to be sent writes it to
    outbox/<role>/, for the role it is sent to. The role that receives it
    keeps it in its own workspace folder, under the same name.
    """

    name: str
    sent_to: str | None = None
    folder: bool = False

    @property
    def sent_to_role(self) -> str | None:
        """Return the role the file is sent to: a site, if it is sent to its site."""
        return Role.SITE if self.sent_to == SITE else self.sent_to

    @property
    def of_site(self) -> bool:
        """Tell whether each site has its own copy (an agent receives every site's)."""
        return SITE in self.name

    def named(self, site: str | None = None) -> str:
        """Return the file's name, for ``site`` if it is per site. Folders end in "/".

        >>> FILES["hashes"].named("site_a"), FILES["tables_folder"].named()
        ('site_a.hashes.pprl', 'tables/')
        """
        return self.name.replace(SITE, str(site)) + ("/" if self.folder else "")

    def written(self, site: str | None = None, held: Iterable[str] = ()) -> str:
        """Return where the writing role keeps the file: in its outbox, if sent.

        A file for a role in ``held``, the roles of the writer's participant,
        is not sent. It stays in the workspace, where the command of that role
        reads it.

        >>> FILES["hashes"].written("site_a"), FILES["linkage"].written("site_a")
        ('outbox/link/site_a.hashes.pprl', 'outbox/site_a/site_a.linkage.pprl')
        >>> FILES["merged"].written(held=["merge", "recipient"])
        'merged.pprl'
        """
        name = self.named(site)
        if self.sent_to is None or self.sent_to in held:
            return name
        return outbox(self.sent_to.replace(SITE, str(site)), name)

    def each(self, site: str | None = None, sites: Sequence[str] = ()) -> list:
        """Return the file's names in a workspace.

        Return ``site``'s copy. If the file is per site and no site is given,
        return each of ``sites``' copies, as an agent receives them.
        """
        if self.of_site and site is None:
            return [self.named(s) for s in sites]
        return [self.named(site)]

    def sites(self, settings: dict) -> list:
        """Return the sites with a copy of the file, from a bundle's ``settings``.

        >>> FILES["tables"].sites({"sites": ["site_a", "site_b"]})
        ['site_a', 'site_b']
        """
        return list(settings.get("sites") or ())


# Every file the roles' commands read and write, keyed by what it is.
FILES = {
    "private_key": File(file_name("private_key", SITE)),
    "public_key": File(file_name("public_key", SITE), Role.COORDINATOR),
    "patients": File(PATIENTS),
    "tables_folder": File(TABLES, folder=True),
    "prepared": File(file_name("prepared", SITE)),
    "hashes": File(file_name("hashes", SITE), Role.LINK),
    "linkage": File(file_name("linkage", SITE), SITE),
    "tables": File(file_name("tables", SITE), Role.MERGE),
    "merged": File(file_name("merged"), Role.RECIPIENT),
    "merged_folder": File("merged", folder=True),
}
# Where receipts are written, in the workspace: they are sent to the coordinator.
RECEIPTS = f"{OUTBOX}/coordinator"
# Where pprl report writes the final report, in the coordinator's workspace. It
# is the coordinator's to keep, and is sent to no role, so it isn't in the outbox.
REPORT = "report.pdf"


def site_files(site: str) -> dict[str, str]:
    """List the files that a site's commands read and write, keyed by what they are.

    The names are as the site has them. An agent receives the files from the
    site's outbox under the same names, in its workspace folder.

    >>> site_files("site_a")["hashes"]
    'site_a.hashes.pprl'
    """
    return {
        "bundle": bundle_name(site),
        **{key: file.named(site) for key, file in FILES.items() if file.of_site},
    }


def receipt_name(owner: str, n: int) -> str:
    """Return the name of ``owner``'s ``n``th receipt.

    After the first, add _2, _3... to the name.
    """
    return msg.DESTROY_RECEIPT_NAME(owner=owner, suffix="" if n == 1 else f"_{n}")


# A receipt's name, as receipt_name gives it: its owner, then any _2.
_RECEIPT = re.compile(rf"({_names.PATTERN})\.receipt(?:_\d+)?\.txt")


def receipt_owner(name: str) -> str | None:
    """Return the owner of the receipt called ``name``, or None if it isn't one.

    >>> [receipt_owner(receipt_name("site_a", n)) for n in (1, 2)]
    ['site_a', 'site_a']
    >>> receipt_owner("site_a.log")
    """
    found = _RECEIPT.fullmatch(name)
    return found.group(1) if found else None
