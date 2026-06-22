from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from tempfile import mkstemp
from typing import TYPE_CHECKING, Any

import pytest
from pytest_twisted import async_yield_fixture
from twisted.cred import checkers, credentials, portal

from scrapy import Spider
from scrapy.core.downloader.handlers.ftp import FTPDownloadHandler
from scrapy.crawler import Crawler
from scrapy.exceptions import NotConfigured
from scrapy.http import HtmlResponse, Request, Response
from scrapy.http.response.text import TextResponse
from scrapy.utils.defer import deferred_f_from_coro_f
from scrapy.utils.misc import build_from_crawler
from scrapy.utils.python import to_bytes
from scrapy.utils.test import get_crawler

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

    from twisted.protocols.ftp import FTPFactory


pytestmark = pytest.mark.requires_reactor  # FTPDownloadHandler requires a reactor


class TestFTPBase(ABC):
    username = "scrapy"
    password = "passwd"
    req_meta: dict[str, Any] = {"ftp_user": username, "ftp_password": password}

    test_files = (
        ("file.txt", b"I have the power!"),
        ("file with spaces.txt", b"Moooooooooo power!"),
        ("html-file-without-extension", b"<!DOCTYPE html>\n<title>.</title>"),
    )

    @abstractmethod
    def _create_files(self, root: Path) -> None:
        raise NotImplementedError

    @abstractmethod
    def _get_factory(self, tmp_path: Path) -> FTPFactory:
        raise NotImplementedError

    @async_yield_fixture  # type: ignore[untyped-decorator]
    async def server_url(self, tmp_path: Path) -> AsyncGenerator[str]:
        from twisted.internet import reactor

        self._create_files(tmp_path)
        factory = self._get_factory(tmp_path)
        port = reactor.listenTCP(0, factory, interface="127.0.0.1")
        portno = port.getHost().port

        yield f"ftp://127.0.0.1:{portno}/"

        await port.stopListening()

    @staticmethod
    @pytest.fixture
    def dh() -> Generator[FTPDownloadHandler]:
        crawler = get_crawler()
        dh = build_from_crawler(FTPDownloadHandler, crawler)

        yield dh

    @deferred_f_from_coro_f
    async def test_ftp_download_success(
        self, server_url: str, dh: FTPDownloadHandler
    ) -> None:
        request = Request(url=server_url + "file.txt", meta=self.req_meta)
        r = await dh.download_request(request)
        assert r.status == 200
        assert r.body == b"I have the power!"
        assert r.headers == {b"Local Filename": [b""], b"Size": [b"17"]}
        assert r.protocol is None

    @deferred_f_from_coro_f
    async def test_ftp_download_path_with_spaces(
        self, server_url: str, dh: FTPDownloadHandler
    ) -> None:
        request = Request(
            url=server_url + "file with spaces.txt",
            meta=self.req_meta,
        )
        r = await dh.download_request(request)
        assert r.status == 200
        assert r.body == b"Moooooooooo power!"
        assert r.headers == {b"Local Filename": [b""], b"Size": [b"18"]}

    @deferred_f_from_coro_f
    async def test_ftp_download_nonexistent(
        self, server_url: str, dh: FTPDownloadHandler
    ) -> None:
        request = Request(url=server_url + "nonexistent.txt", meta=self.req_meta)
        r = await dh.download_request(request)
        assert r.status == 404
        assert r.body == b"['550 nonexistent.txt: No such file or directory.']"

    @deferred_f_from_coro_f
    async def test_ftp_local_filename(
        self, server_url: str, dh: FTPDownloadHandler
    ) -> None:
        f, local_fname = mkstemp()
        fname_bytes = to_bytes(local_fname)
        local_path = Path(local_fname)
        os.close(f)
        meta = {"ftp_local_filename": fname_bytes}
        meta.update(self.req_meta)
        request = Request(url=server_url + "file.txt", meta=meta)
        r = await dh.download_request(request)
        assert r.body == fname_bytes
        assert r.headers == {b"Local Filename": [fname_bytes], b"Size": [b"17"]}
        assert local_path.exists()
        assert local_path.read_bytes() == b"I have the power!"
        local_path.unlink()

    @pytest.mark.parametrize(
        ("filename", "response_class"),
        [
            ("file.txt", TextResponse),
            ("html-file-without-extension", HtmlResponse),
        ],
    )
    @deferred_f_from_coro_f
    async def test_response_class(
        self,
        filename: str,
        response_class: type[Response],
        server_url: str,
        dh: FTPDownloadHandler,
    ) -> None:
        meta = {}
        meta.update(self.req_meta)
        request = Request(url=server_url + filename, meta=meta)
        r = await dh.download_request(request)
        assert type(r) is response_class  # pylint: disable=unidiomatic-typecheck

    @staticmethod
    def _patch_lose_connection_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        # Regression spy for #7602: capture every transport.loseConnection() call
        # made on the FTPClient the handler creates.
        from twisted.internet.protocol import ClientCreator

        calls: list[Any] = []
        original_connectTCP = ClientCreator.connectTCP

        def spy_connectTCP(self: Any, *args: Any, **kwargs: Any) -> Any:
            d = original_connectTCP(self, *args, **kwargs)

            def on_client(client: Any) -> Any:
                original_lose = client.transport.loseConnection

                def tracking_lose() -> Any:
                    calls.append(client)
                    return original_lose()

                client.transport.loseConnection = tracking_lose
                return client

            d.addCallback(on_client)
            return d

        monkeypatch.setattr(ClientCreator, "connectTCP", spy_connectTCP)
        return calls

    @deferred_f_from_coro_f
    async def test_ftp_client_transport_closed_after_success(
        self,
        server_url: str,
        dh: FTPDownloadHandler,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Regression test for #7602: the FTPClient transport must be closed
        # after a successful download, not leaked to the GC.
        calls = self._patch_lose_connection_spy(monkeypatch)
        request = Request(url=server_url + "file.txt", meta=self.req_meta)
        r = await dh.download_request(request)
        assert r.status == 200
        assert calls, "FTPClient transport.loseConnection was not called after success"

    @deferred_f_from_coro_f
    async def test_ftp_client_transport_closed_after_command_failed(
        self,
        server_url: str,
        dh: FTPDownloadHandler,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Regression test for #7602: the FTPClient transport must be closed
        # even when the server returns a 550 (mapped to HTTP 404).
        calls = self._patch_lose_connection_spy(monkeypatch)
        request = Request(url=server_url + "nonexistent.txt", meta=self.req_meta)
        r = await dh.download_request(request)
        assert r.status == 404
        assert calls, (
            "FTPClient transport.loseConnection was not called after CommandFailed"
        )

    @deferred_f_from_coro_f
    async def test_ftp_local_filename_closed_after_command_failed(
        self,
        server_url: str,
        dh: FTPDownloadHandler,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Regression test for #7602: when ftp_local_filename is set and the
        # server returns 550, the local file handle must be closed (previously
        # leaked because the CommandFailed branch skipped protocol.close()).
        from scrapy.core.downloader.handlers import ftp as ftp_module

        protocols: list[ftp_module.ReceivedDataProtocol] = []
        original_init = ftp_module.ReceivedDataProtocol.__init__

        def tracking_init(
            self: ftp_module.ReceivedDataProtocol,
            filename: bytes | None = None,
        ) -> None:
            original_init(self, filename)
            protocols.append(self)

        monkeypatch.setattr(
            ftp_module.ReceivedDataProtocol, "__init__", tracking_init
        )

        f, local_fname = mkstemp()
        os.close(f)
        local_path = Path(local_fname)
        try:
            meta = {"ftp_local_filename": to_bytes(local_fname)}
            meta.update(self.req_meta)
            request = Request(url=server_url + "nonexistent.txt", meta=meta)
            r = await dh.download_request(request)
            assert r.status == 404
            assert protocols, "ReceivedDataProtocol was never instantiated"
            assert protocols[0].body.closed, (
                "Local file handle was leaked after CommandFailed"
            )
        finally:
            if local_path.exists():
                local_path.unlink()


class TestFTP(TestFTPBase):
    def _create_files(self, root: Path) -> None:
        userdir = root / self.username
        userdir.mkdir()
        for filename, content in self.test_files:
            (userdir / filename).write_bytes(content)

    def _get_factory(self, root):
        from twisted.protocols.ftp import FTPFactory, FTPRealm

        realm = FTPRealm(anonymousRoot=str(root), userHome=str(root))
        p = portal.Portal(realm)
        users_checker = checkers.InMemoryUsernamePasswordDatabaseDontUse()
        users_checker.addUser(self.username, self.password)
        p.registerChecker(users_checker, credentials.IUsernamePassword)
        return FTPFactory(portal=p)

    @deferred_f_from_coro_f
    async def test_invalid_credentials(
        self, server_url: str, dh: FTPDownloadHandler, reactor_pytest: str
    ) -> None:
        if reactor_pytest == "asyncio" and sys.platform == "win32":
            pytest.skip(
                "This test produces DirtyReactorAggregateError on Windows with asyncio"
            )

        from twisted.protocols.ftp import ConnectionLost

        meta = dict(self.req_meta)
        meta.update({"ftp_password": "invalid"})
        request = Request(url=server_url + "file.txt", meta=meta)
        with pytest.raises(ConnectionLost):
            await dh.download_request(request)


class TestAnonymousFTP(TestFTPBase):
    username = "anonymous"
    req_meta = {}

    def _create_files(self, root: Path) -> None:
        for filename, content in self.test_files:
            (root / filename).write_bytes(content)

    def _get_factory(self, tmp_path):
        from twisted.protocols.ftp import FTPFactory, FTPRealm

        realm = FTPRealm(anonymousRoot=str(tmp_path))
        p = portal.Portal(realm)
        p.registerChecker(checkers.AllowAnonymousAccess(), credentials.IAnonymous)
        return FTPFactory(portal=p, userAnonymous=self.username)


def test_not_configured_without_reactor() -> None:
    crawler = Crawler(Spider, {"TWISTED_REACTOR_ENABLED": False})
    with pytest.raises(NotConfigured):
        FTPDownloadHandler.from_crawler(crawler)
