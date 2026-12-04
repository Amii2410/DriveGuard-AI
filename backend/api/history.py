"""Session History and Analytics REST Endpoints for DriveGuard AI (Milestone 13C).

Exposes stored session metadata, aggregate vigilance statistics, and individual
session transition timelines for frontend dashboards and analytics charts.
"""

import logging
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.services.history_service import HistoryService, get_history_service

logger = logging.getLogger("driveguard.backend.api.history")

router = APIRouter(prefix="/history", tags=["History & Analytics"])


@router.get(
    "/sessions",
    summary="List Historic Monitoring Sessions",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Paginated list of historic driver monitoring sessions."},
    },
)
async def list_historic_sessions(
    limit: Annotated[int, Query(ge=1, le=500, description="Page limit (1 to 500).")] = 50,
    offset: Annotated[int, Query(ge=0, description="Offset for pagination.")] = 0,
    source_type: Annotated[Optional[str], Query(description="Filter by 'webcam', 'video', or 'all'.")] = None,
    session_status: Annotated[Optional[str], Query(alias="status", description="Filter by session status.")] = None,
    start_after: Annotated[Optional[float], Query(description="Minimum start epoch seconds.")] = None,
    end_before: Annotated[Optional[float], Query(description="Maximum start epoch seconds.")] = None,
    search: Annotated[Optional[str], Query(description="Search by session ID, source, or status.")] = None,
    exclude_short_runs: Annotated[bool, Query(description="Exclude sub-second (<=30 frame) probe/test runs.")] = False,
    sort_by: Annotated[str, Query(description="Sort column.")] = "start_time",
    sort_dir: Annotated[str, Query(description="Sort direction ('asc' or 'desc').")] = "desc",
    service: HistoryService = Depends(get_history_service),
) -> Dict[str, Any]:
    """Retrieves a filtered, sorted, paginated list of recorded sessions."""
    try:
        data = service.list_sessions(
            limit=limit,
            offset=offset,
            source_type=source_type,
            status=session_status,
            start_after=start_after,
            end_before=end_before,
            search=search,
            exclude_short_runs=exclude_short_runs,
            sort_by=sort_by,
            sort_dir=sort_dir,
        )
        return {
            "success": True,
            **data,
        }
    except Exception as exc:
        logger.error(f"Error querying historic sessions: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to query historic sessions: {exc}",
        ) from exc


@router.get(
    "/sessions/{session_id}",
    summary="Get Detailed Session Record",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Detailed session record with risk transition timeline."},
        404: {"description": "Session ID not found in database."},
    },
)
async def get_session_details(
    session_id: str,
    service: HistoryService = Depends(get_history_service),
) -> Dict[str, Any]:
    """Retrieves a single session record along with its complete risk transition event log."""
    try:
        session_data = service.get_session_details(session_id)
        if session_data is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found in history.",
            )
        return {
            "success": True,
            "session": session_data,
            "transitions": session_data.get("transitions", []),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error querying session details for {session_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve session details: {exc}",
        ) from exc


@router.get(
    "/summary",
    summary="Get Vigilance Analytics Summary",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Aggregated analytics summary across matching monitoring sessions."},
    },
)
async def get_analytics_summary(
    source_type: Annotated[Optional[str], Query(description="Filter by 'webcam', 'video', or 'all'.")] = None,
    session_status: Annotated[Optional[str], Query(alias="status", description="Filter by session status.")] = None,
    start_after: Annotated[Optional[float], Query(description="Minimum start epoch seconds.")] = None,
    end_before: Annotated[Optional[float], Query(description="Maximum start epoch seconds.")] = None,
    search: Annotated[Optional[str], Query(description="Search by session ID, source, or status.")] = None,
    exclude_short_runs: Annotated[bool, Query(description="Exclude sub-second (<=30 frame) probe/test runs.")] = False,
    service: HistoryService = Depends(get_history_service),
) -> Dict[str, Any]:
    """Computes genuine aggregate vigilance statistics across matching monitoring sessions."""
    try:
        summary = service.get_analytics_summary(
            source_type=source_type,
            status=session_status,
            start_after=start_after,
            end_before=end_before,
            search=search,
            exclude_short_runs=exclude_short_runs,
        )
        return {
            "success": True,
            "summary": summary,
        }
    except Exception as exc:
        logger.error(f"Error querying analytics summary: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute analytics summary: {exc}",
        ) from exc
